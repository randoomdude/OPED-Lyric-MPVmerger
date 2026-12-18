local mp = require "mp"
local utils = require "mp.utils"
if mp.get_script_name():match("^lyric_mpvmerger%d+$") then return end
local mp_options = require("mp.options")
local opts = {
    engine = "",
    python = "",
    entry = "",
    enabled = true,
    display = "",
    osd_notifications = true,
    skip_embedded_libmpv = true,
}
mp_options.read_options(opts, "lyric_mpvmerger")

local generation, job, session = 0, nil, ""
local tracks, owned, override, paused = {}, nil, nil, false
local reports, status = {}, "Waiting for an episode"
local request_path, sequence = nil, 0
local retry_timer, pending, attempts, outcomes, starts = nil, {}, {}, {}, {}
local refinements = {}
local display_mode = nil
local osd_enabled = opts.osd_notifications ~= false
local display_order = { "both", "japanese", "english", "none" }
local display_labels = { both = "JP + EN", japanese = "Japanese only", english = "English only", none = "Off" }
local valid_displays = { both = true, japanese = true, english = true, none = true }
local manual_display_override = false

local function is_embedded_libmpv()
    return opts.skip_embedded_libmpv and mp.get_property("vo") == "libmpv"
end

local function refresh_options()
    mp_options.read_options(opts, "lyric_mpvmerger")
    osd_enabled = opts.osd_notifications ~= false
    if not manual_display_override then
        local cfg_display = (opts.display or ""):lower()
        display_mode = valid_displays[cfg_display] and cfg_display or nil
    end
end
refresh_options()

local function discard_request()
    if request_path then os.remove(request_path); request_path = nil end
end

local function selected()
    return tonumber(mp.get_property("secondary-sid"))
end

local function style(value)
    pcall(mp.set_property, "file-local-options/secondary-sub-ass-override", value)
end

local function clear()
    generation = generation + 1
    if job then mp.abort_async_command(job); job = nil end
    if retry_timer then retry_timer:kill(); retry_timer = nil end
    pending, attempts, outcomes, starts, refinements = {}, {}, {}, {}, {}
    discard_request()
    if override then style(override) end
    tracks, reports, owned, override, paused = {}, {}, nil, nil, false
end

local function choose()
    if #tracks == 0 or paused then return end
    local current = selected()
    if (owned and current ~= owned) or (not owned and current) then
        paused = true -- The viewer selected a different secondary track.
        if override then style(override); override = nil end
        return
    end
    local time = mp.get_property_number("time-pos", 0)
    local next_track = tracks[#tracks]
    for _, track in ipairs(tracks) do
        if time < track.finish then next_track = track; break end
    end
    if next_track.id == current then return end
    if not override then
        override = mp.get_property("secondary-sub-ass-override")
        if override then style("no") end
    end
    mp.set_property("file-local-options/secondary-sid", tostring(next_track.id))
    owned = next_track.id
end

local function notify(text, seconds, force)
    if force or osd_enabled then mp.osd_message(text, seconds or 3.5) end
end

local function canonical(s) return (s:gsub("\\", "/")) end

local function find_slot(slot)
    for i, track in ipairs(tracks) do
        if track.slot == slot then return i, track end
    end
end

local function attach(track)
    local index, previous = find_slot(track.slot)
    -- ASS files are content-addressed, so identical paths need no reload.
    if previous and previous.path == track.path then return end
    local sid = mp.get_property("sid", "no")
    if track.input_path then
        for _, existing in ipairs(mp.get_property_native("track-list", {})) do
            if existing.type == "sub" and tostring(existing.id) == sid and existing["external-filename"]
               and canonical(existing["external-filename"]) == canonical(track.input_path) then
                mp.msg.info("Episode lyric sidecar is already the primary track")
                return
            end
        end
    end
    local secondary = selected()
    local title = "Lyric-MPVmerger " .. track.slot .. " · " .. track.title
    local ok = pcall(mp.commandv, "sub-add", track.path, "auto", title, "jpn")
    if not ok then mp.msg.warn("Could not load the generated subtitle track"); return end
    for _, item in ipairs(mp.get_property_native("track-list", {})) do
        if item.type == "sub" and item.title == title and item["external-filename"]
           and canonical(item["external-filename"]) == canonical(track.path) then
            if mp.get_property_number("sid") == item.id then mp.set_property("sid", sid) end
            if not secondary and selected() == item.id then mp.set_property("secondary-sid", "no") end
            if previous then
                if not paused and owned == previous.id and secondary == previous.id then
                    mp.set_property("file-local-options/secondary-sid", tostring(item.id))
                    if selected() ~= item.id then
                        pcall(mp.commandv, "sub-remove", item.id)
                        return
                    end
                    owned = item.id
                end
                table.remove(tracks, index)
            end
            table.insert(tracks, { id=item.id, slot=track.slot, path=track.path, start=track.start, finish=track["end"] })
            table.sort(tracks, function(a,b) return a.start < b.start end)
            choose()
            mp.msg.info("Loaded " .. title .. " (" .. track.origin .. ")")
            if previous then
                if selected() ~= previous.id and mp.get_property_number("sid") ~= previous.id then
                    pcall(mp.commandv, "sub-remove", previous.id)
                end
            else
                notify("Lyric-MPVmerger: " .. track.slot .. " ready · " .. track.title, 3.5)
            end
            return
        end
    end
    mp.msg.warn("Subtitle track was added but its track ID could not be determined")
end

local function file_exists(p)
    local info = p and utils.file_info(p)
    return info and info.is_file
end

local function base_command()
    local engine = os.getenv("LYRIC_MPVMERGER_EXE") or opts.engine
    if engine and engine ~= "" then return {engine} end
    local entry = os.getenv("LYRIC_MPVMERGER_ENTRY") or opts.entry
    if entry and entry ~= "" then
        local python = os.getenv("LYRIC_MPVMERGER_PYTHON") or opts.python
        return {python ~= "" and python or "python", entry}
    end
    -- Portable relative lookup next to this Lua script (e.g. extracted ZIP).
    local script_dir = mp.get_script_directory()
    if script_dir and script_dir ~= "" then
        for _, rel in ipairs({"Lyric-MPVmerger.exe", "../Lyric-MPVmerger.exe", "../../Lyric-MPVmerger.exe", "Lyric-MPVmerger", "../Lyric-MPVmerger"}) do
            local candidate = utils.join_path(script_dir, rel)
            if file_exists(candidate) then return {candidate} end
        end
    end
end

local function worker_args(subcommand)
    local cmd = base_command()
    if not cmd then return nil end
    table.insert(cmd, subcommand or "resolve")
    return cmd
end

local function preload_daemon()
    if is_embedded_libmpv() or not opts.enabled or display_mode == "none" then return end
    local args = worker_args("warmup")
    if not args then return end
    mp.command_native_async({name="subprocess", playback_only=false, capture_stdout=false, capture_stderr=false, args=args}, function() end)
end

local request
local function schedule_retry(ticket)
    if retry_timer or not next(pending) then return end
    retry_timer = mp.add_timeout(25, function()
        retry_timer = nil
        if ticket ~= generation then return end
        if job then schedule_retry(ticket); return end
        local slot = pending.OP and "OP" or "ED"
        pending[slot] = nil
        attempts[slot] = (attempts[slot] or 0) + 1
        request(slot, ticket, true)
    end)
end

request = function(slot, ticket, retry_only, refinement)
    local args = worker_args()
    if not args then status = "Set the Lyric-MPVmerger engine path or launch from Lyric-MPVmerger."; return end
    local path = mp.get_property("path")
    if not path then return end
    if not path:match("^%a[%w+.-]*://") then
        path = utils.join_path(mp.get_property("working-directory", ""), path)
    end
    local streams = {}
    for _, t in ipairs(mp.get_property_native("track-list", {})) do
        if not t.external and (t.type == "audio" or t.type == "sub") then
            table.insert(streams, {type=t.type, index=t["ff-index"], lang=t.lang, title=t.title,
                                   codec=t.codec, selected=t.selected})
        end
    end
    local specified = os.getenv("LYRIC_MPVMERGER_OVERRIDE_SOURCE")
    local override_applies = not specified or path == specified
    local payload = {
        path=path, title=mp.get_property("media-title", ""), duration=mp.get_property_number("duration", 0),
        seekable=mp.get_property_native("seekable"), chapters=mp.get_property_native("chapter-list", {}),
        tracks=streams, slot=slot, session=session, display=display_mode,
        progressive=true, refinement=refinement,
        series=override_applies and os.getenv("LYRIC_MPVMERGER_SERIES") or nil,
        episode=override_applies and tonumber(os.getenv("LYRIC_MPVMERGER_EPISODE") or "") or nil
    }
    -- The Windows subprocess backend can return empty stdin. Hand off a per-job file instead.
    sequence = sequence + 1
    local tmp = os.getenv("TEMP") or os.getenv("TMPDIR") or os.getenv("TMP") or "/tmp"
    local tag = (session .. "-" .. tostring(sequence) .. "-" .. tostring({})):gsub("[^%w-]", "")
    request_path = utils.join_path(tmp, "lyric-mpvmerger-" .. tag .. ".json")
    local packet = utils.format_json(payload)
    local file = io.open(request_path, "wb")
    if file then
        local written = file:write(packet)
        local closed = file:close()
        if not written or not closed then discard_request(); status = "Could not write the player request"; return end
        table.insert(args, "--request"); table.insert(args, request_path)
    else
        request_path = nil
        table.insert(args, "--request-json"); table.insert(args, packet)
    end
    status = refinement and ("Updating " .. slot .. " translation") or ("Finding " .. slot .. " lyrics")
    job = mp.command_native_async({name="subprocess", playback_only=true, capture_stdout=true, capture_stderr=true,
        args=args, capture_size=1048576}, function(success, res, err)
        if generation ~= ticket then return end
        discard_request()
        job = nil
        local answer = success and res and res.stdout and utils.parse_json(res.stdout)
        local complete = false
        if answer and answer.tracks then
            if answer.osd_notifications ~= nil then osd_enabled = answer.osd_notifications and (opts.osd_notifications ~= false) end
            if answer.refinement and not refinement then
                table.insert(refinements, {slot=slot, token=answer.refinement})
            end
            if #answer.tracks > 0 or not reports[slot] then reports[slot] = answer.report end
            if answer.placements and answer.placements[slot] then starts[slot] = answer.placements[slot].start end
            pending[slot] = answer.retry_when_buffered and (attempts[slot] or 0) < 2 or nil
            outcomes[slot] = #answer.tracks > 0 and "ready" or (pending[slot] and "waiting for stream" or "needs review")
            for _, track in ipairs(answer.tracks) do
                if not (answer.refinement and find_slot(track.slot)) then attach(track) end
                if track.slot == "OP/ED" then complete = true; outcomes.ED = "ready"; reports.ED = answer.report end
            end
            for _, note in ipairs(answer.notes or {}) do mp.msg.info(note) end
            if #answer.tracks == 0 and not answer.refinement then status = answer.notes[#answer.notes] or "No confident lyric match" end
        else
            status = answer and answer.message or ("Lyric-MPVmerger worker could not finish (" .. tostring(err or (res and res.status) or "no response") .. ")")
            mp.msg.warn(status)
            outcomes[slot] = "unavailable"
        end
        if find_slot(slot) then outcomes[slot] = "ready"
        elseif answer and answer.refinement then outcomes[slot] = "translating" end
        if slot == "OP" and not complete and not retry_only then
            request("ED", ticket)
        elseif #refinements > 0 then
            local next_job = table.remove(refinements, 1)
            request(next_job.slot, ticket, true, next_job.token)
        else
            status = "Lyric-MPVmerger · OP " .. (outcomes.OP or "pending") .. " · ED " .. (outcomes.ED or "pending")
            if outcomes[slot] ~= "ready" then notify(status, 4) end
            schedule_retry(ticket)
        end
    end)
end

local function start()
    clear()
    if is_embedded_libmpv() then
        status = "Managed by host player"
        return
    end
    refresh_options()
    if not opts.enabled or display_mode == "none" then
        status = "Lyric-MPVmerger · Off"
        return
    end
    session = tostring(mp.get_time()) .. "-" .. tostring(mp.get_property("pid", "")) .. "-" .. tostring(generation)
    request("OP", generation)
end

mp.register_event("file-loaded", start)
mp.register_event("end-file", clear)
mp.register_event("shutdown", clear)
mp.observe_property("time-pos", "number", choose)
preload_daemon()
mp.add_key_binding("Ctrl+Alt+l", "status", function()
    if is_embedded_libmpv() then return end
    mp.osd_message(status, 4)
end)
mp.add_key_binding("Ctrl+Alt+k", "cycle-display", function()
    if is_embedded_libmpv() then return end
    manual_display_override = true
    local next_idx = 2
    for i, m in ipairs(display_order) do
        if m == display_mode then next_idx = (i % #display_order) + 1; break end
    end
    display_mode = display_order[next_idx]
    notify("Lyric-MPVmerger display: " .. display_labels[display_mode], 3, true)
    if not mp.get_property("path") then return end
    if owned and selected() == owned then mp.set_property("file-local-options/secondary-sid", "no") end
    for _, t in ipairs(tracks) do pcall(mp.commandv, "sub-remove", t.id) end
    clear()
    if display_mode == "none" then
        status = "Lyric-MPVmerger · Off"
        return
    end
    request("OP", generation)
end)
mp.add_key_binding("Ctrl+Alt+r", "retry", function()
    if is_embedded_libmpv() then return end
    if job then mp.osd_message(status, 3); return end
    -- Keep ownership of existing tracks so retry can add an unbuffered ending without duplication.
    if mp.get_property("path") then request("OP", generation) end
end)
mp.add_key_binding("Ctrl+Alt+j", "reports", function()
    if is_embedded_libmpv() then return end
    local slot = "OP"
    if starts.ED and mp.get_property_number("time-pos", 0) >= starts.ED then slot = "ED" end
    local path = reports[slot] or reports.ED
    if not path then mp.osd_message(status, 3); return end
    local args = worker_args()
    args[#args] = "open-report"; table.insert(args, path)
    mp.command_native_async({name="subprocess", args=args, playback_only=false}, function() end)
end)
