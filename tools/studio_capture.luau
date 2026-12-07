--!nocheck
-- Renders the LT2NavAR training set from Roblox Studio (Edit mode).
-- Run through the Studio MCP execute_luau tool (or paste into the command bar) while
-- tools/capture_server.py is running. Never saves the place; everything it creates lives in
-- Workspace._NavCapture and is removed (and Lighting restored) when it finishes or is stopped.
--   stop:  workspace._NavCapture:SetAttribute("stop", true)
local CFG = {
	server = "http://127.0.0.1:8766",
	startIndex = 0,
	limit = math.huge, -- max shots this run
	settleFrames = 7, -- frames to wait after posing before the shot
	switchWait = 1.0,
	farFrames = 40, -- after a long jump Studio needs ~5 frames before local lights/geometry show up
	lightWarmup = 8, -- seconds to wait after changing Lighting properties
	keep = false, -- debug: leave the scene in place when done
}

local HS = game:GetService("HttpService")
local RS = game:GetService("RunService")
local Lighting = game:GetService("Lighting")
local cam = workspace.CurrentCamera

local folder = workspace:FindFirstChild("_NavCapture")
if folder then
	folder:SetAttribute("stop", true) -- ask any older run to stop
	task.wait(1)
	folder:Destroy()
end
folder = Instance.new("Folder")
folder.Name = "_NavCapture"
folder.Parent = workspace

-- ---------------------------------------------------------------- lighting save/restore
local LPROPS = { "Ambient", "OutdoorAmbient", "FogColor", "FogEnd", "FogStart", "ClockTime", "Brightness" }
local saved = {}
for _, p in ipairs(LPROPS) do saved[p] = Lighting[p] end
local savedCam = { cf = cam.CFrame, fov = cam.FieldOfView, type = cam.CameraType }

local function restore()
	for _, p in ipairs(LPROPS) do Lighting[p] = saved[p] end
	cam.CameraType = savedCam.type
	cam.FieldOfView = savedCam.fov
	cam.CFrame = savedCam.cf
	if folder then folder:Destroy() end
end

local function c3(r, g, b) return Color3.fromRGB(r, g, b) end
local function lerp(a, b, t) return a + (b - a) * t end

-- Lighting matched to the live game: inside Region_CaveMaze the client shows essentially no ambient light,
-- only vehicle headlights (unlit pixels ~= 14/255 after the place's ColorCorrection). Outside: LocalLighting "Outdoors".
local CAVE = game.ReplicatedStorage.Regions:FindFirstChild("Region_CaveMaze")
local function inCave(p)
	if not CAVE then return p.Y < -59 end
	local l = CAVE.CFrame:PointToObjectSpace(p)
	local h = CAVE.Size / 2
	return math.abs(l.X) <= h.X and math.abs(l.Y) <= h.Y + 2 and math.abs(l.Z) <= h.Z
end
-- Changing any Lighting property makes Studio rebuild lighting over several frames (local lights render
-- black meanwhile), so only write properties that actually change and report whether anything changed.
local function setL(prop, v)
	local cur = Lighting[prop]
	local same
	if typeof(v) == "Color3" then
		same = math.abs(cur.R - v.R) + math.abs(cur.G - v.G) + math.abs(cur.B - v.B) < 1e-3
	else
		same = math.abs(cur - v) < 1e-3
	end
	if not same then Lighting[prop] = v end
	return not same
end
local function applyLighting(camPos, clock)
	local changed = setL("FogStart", 0)
	if inCave(camPos) then
		changed = setL("Brightness", 0) or changed
		changed = setL("Ambient", c3(0, 0, 0)) or changed
		changed = setL("OutdoorAmbient", c3(0, 0, 0)) or changed
		changed = setL("FogColor", c3(0, 0, 0)) or changed
		changed = setL("FogEnd", 600) or changed
		return changed
	end
	-- outdoors: quantise the clock to 3-hour steps (server groups samples by this) so lighting rarely changes
	clock = (math.floor(clock / 3 + 0.5) * 3) % 24
	local sun = math.sin(math.pi * (clock - 6) / 12)
	local t = math.clamp((sun + 0.5) / 1.05, 0, 1)
	changed = setL("ClockTime", clock) or changed
	changed = setL("Brightness", saved.Brightness) or changed
	changed = setL("OutdoorAmbient", c3(lerp(90, 220, t), lerp(90, 220, t), lerp(180, 220, t))) or changed
	changed = setL("FogColor", c3(lerp(90, 170, t), lerp(90, 170, t), lerp(180, 170, t))) or changed
	changed = setL("FogEnd", lerp(900, 6400, t)) or changed
	changed = setL("Ambient", c3(25, 25, 25)) or changed
	return changed
end

-- ---------------------------------------------------------------- vehicles
local vehicles = {}
local PARK = CFrame.new(0, -4000, 0)
for _, name in ipairs({ "Pickup1", "UtilityTruck", "UtilityTruck2", "ATV" }) do
	local src = game.ServerStorage.Purchasables.Vehicles:FindFirstChild(name)
	src = src and src:FindFirstChild(name .. "_Vehicle")
	src = src and (src:FindFirstChild("Model") or src)
	if src then
		local m = src:Clone()
		for _, d in ipairs(m:GetDescendants()) do
			if d:IsA("BaseScript") then d:Destroy()
			elseif d:IsA("BasePart") then d.Anchored = true; d.CanCollide = false; d.CanQuery = false
			end
		end
		local lights = {}
		for _, d in ipairs(m:GetDescendants()) do
			if d:IsA("Light") and d.Parent and d.Parent.Name == "Lamp" then table.insert(lights, d) end
		end
		local seat = m:FindFirstChild("DriveSeat", true)
		local bbcf, bbsize = m:GetBoundingBox()
		local look = seat and seat.CFrame.LookVector or bbcf.LookVector
		look = Vector3.new(look.X, 0, look.Z).Unit
		local bottom = bbcf.Position - Vector3.new(0, bbsize.Y / 2, 0)
		local upright = CFrame.lookAt(bottom, bottom + look)
		local off = upright:ToObjectSpace(m:GetPivot())
		local seatOff = seat and upright:ToObjectSpace(seat.CFrame) or CFrame.new(0, 4, 0)
		for _, l in ipairs(lights) do l.Enabled = true end -- lamps stay on (parked vehicles are far below the map)
		m.Parent = folder
		m:PivotTo(PARK)
		vehicles[name] = { model = m, lights = lights, off = off, seatOff = seatOff, height = bbsize.Y }
	end
end

-- driver rig (R6 NPC) so the car isn't empty
local driver
do
	local src = workspace.Region_MazeCave:FindFirstChild("Joel")
	if src then
		driver = src:Clone()
		for _, d in ipairs(driver:GetDescendants()) do
			if d:IsA("BaseScript") then d:Destroy()
			elseif d:IsA("BasePart") then d.Anchored = true; d.CanCollide = false; d.CanQuery = false end
		end
		driver.Parent = folder
		driver:PivotTo(PARK)
	end
end

local rayParams = RaycastParams.new()
rayParams.FilterType = Enum.RaycastFilterType.Exclude
rayParams.FilterDescendantsInstances = { folder }
rayParams.IgnoreWater = true

local function placeVehicle(name, pos, yaw, lampsOn)
	for n, v in pairs(vehicles) do
		if n ~= name then v.model:PivotTo(PARK) end
	end
	local v = vehicles[name] or vehicles.Pickup1
	local base = CFrame.new(pos) * CFrame.Angles(0, yaw, 0)
	v.model:PivotTo(base * v.off)
	-- toggling Light.Enabled makes the light take many frames to appear, so only touch it when it changes
	local toggled = false
	for _, l in ipairs(v.lights) do
		if l.Enabled ~= lampsOn then l.Enabled = lampsOn; toggled = true end
	end
	local seatCF = base * v.seatOff
	if driver then driver:PivotTo(seatCF * CFrame.new(0, 2.6, 0)) end
	return v, base, seatCF, toggled
end

local probe = Instance.new("Part")
probe.Shape = Enum.PartType.Ball
probe.Size = Vector3.new(1.6, 1.6, 1.6)
probe.Anchored = true; probe.CanCollide = false; probe.CanTouch = false; probe.CanQuery = false
probe.Transparency = 1
probe.Position = PARK.Position
probe.Parent = folder
local probeParams = OverlapParams.new()
probeParams.FilterType = Enum.RaycastFilterType.Exclude
probeParams.FilterDescendantsInstances = { folder }

local function poseCamera(s, base, seatCF)
	local c = s.cam
	local head = seatCF.Position + Vector3.new(0, 3.2, 0)
	if c.first then
		local cf = CFrame.new(head) * CFrame.Angles(0, s.yaw + c.orbit * 0.3, 0) * CFrame.Angles(c.pitch * 0.5, 0, 0)
		return cf
	end
	local focus = base.Position + Vector3.new(0, c.focus_h, 0)
	local rot = CFrame.Angles(0, s.yaw + c.orbit, 0) * CFrame.Angles(c.pitch, 0, 0)
	local look = rot.LookVector
	local want = focus - look * c.dist
	-- Roblox camera occlusion ("Popper"): pull the camera in front of whatever blocks the view
	local hit = workspace:Raycast(focus, want - focus, rayParams)
	local p = want
	if hit then p = hit.Position + hit.Normal * 1.0 + look * 1.0 end
	-- keep the near plane out of walls: step toward the focus until the camera sits in free space
	-- exact-geometry test: GetPartBoundsInRadius uses bounding boxes, which for wedges (ramps, sloped sand)
	-- include the empty air above the slope and wrongly rejected ~22% of shots
	for _ = 1, 30 do
		probe.Position = p
		local blockers = workspace:GetPartsInPart(probe, probeParams)
		local solid = false
		for _, b in ipairs(blockers) do
			if b.CanCollide and b.Transparency < 1 then solid = true break end
		end
		if not solid then return CFrame.new(p) * rot.Rotation end
		local gap = (focus - p).Magnitude
		if gap < 0.5 then return nil end -- the focus itself is inside geometry: unusable sample
		p = p + (focus - p).Unit * math.min(1, gap)
	end
	return nil
end

local function waitFrames(n)
	for _ = 1, n do RS.Heartbeat:Wait() end -- RenderStepped does not fire in Edit mode
end

local function post(path, tbl)
	-- retry while the server can't see the window (screen locked, Studio on another Space, ...)
	while true do
		local ok, res = pcall(function()
			return HS:PostAsync(CFG.server .. path, HS:JSONEncode(tbl), Enum.HttpContentType.ApplicationJson)
		end)
		if ok then return HS:JSONDecode(res) end
		if folder:GetAttribute("stop") then error("stopped") end
		folder:SetAttribute("waiting", tostring(res))
		task.wait(5)
	end
end

-- ---------------------------------------------------------------- calibration
-- The Studio MCP restores Camera.CameraType when the execute_luau call that spawned us returns; with a
-- non-Scriptable type the editor camera takes the view back, so wait for that and re-assert every shot.
task.wait(1.0)
cam.CameraType = Enum.CameraType.Scriptable
game:GetService("Selection"):Set({})
local calib = Instance.new("Part")
calib.Anchored = true
calib.Material = Enum.Material.Neon
calib.Color = Color3.fromRGB(255, 0, 255)
calib.Size = Vector3.new(2000, 2000, 1)
calib.CFrame = CFrame.new(0, 3000, -20)
calib.Parent = folder
cam.FieldOfView = 70
cam.CFrame = CFrame.new(0, 3000, 0)
waitFrames(4)
cam.CameraType = Enum.CameraType.Scriptable
cam.CFrame = CFrame.new(0, 3000, 0)
calib.CFrame = cam.CFrame * CFrame.new(0, 0, -20)
waitFrames(4)
local cal
local cok, cerr = pcall(function() cal = post("/calibrate", {}) end)
calib:Destroy()
if not cok then restore() error(cerr) end
local vw, vh = cal.w, cal.h
local fov = 70
if vw / vh < 16 / 9 then
	fov = math.deg(2 * math.atan(math.tan(math.rad(35)) * (16 / 9) / (vw / vh)))
end
cam.FieldOfView = fov
print(("[NavCapture] viewport %dx%d -> Studio FOV %.2f"):format(vw, vh, fov))

-- ---------------------------------------------------------------- frame marker
-- A neon cube near the top-left corner of the view (outside the 16:9 training crop) whose colour encodes
-- shot id % 8; the server only accepts a frame whose marker matches, so images can't be stale.
local marker = Instance.new("Part")
marker.Name = "FrameMarker"
marker.Anchored = true; marker.CanCollide = false; marker.CanQuery = false; marker.CastShadow = false
marker.Material = Enum.Material.Neon
marker.Size = Vector3.new(0.012, 0.012, 0.012)
marker.Parent = folder
local tv = math.tan(math.rad(fov) / 2)
local th = tv * vw / vh
local MARK_DEPTH = 0.2 -- just past the 0.1 near plane, so cab roofs/pillars in first person cannot hide it
local markerOffset = CFrame.new(-th * MARK_DEPTH * 0.93, tv * MARK_DEPTH * 0.93, -MARK_DEPTH)
local function setMarker(id, camcf)
	local k = id % 8
	marker.Color = Color3.new(bit32.band(k, 1) > 0 and 1 or 0, bit32.band(k, 2) > 0 and 1 or 0, bit32.band(k, 4) > 0 and 1 or 0)
	marker.CFrame = camcf * markerOffset
end

-- ---------------------------------------------------------------- main loop
local shots, idx = 0, CFG.startIndex
local prevPos = Vector3.new(1e6, 0, 0)
local prevVehicle = nil
local ok, err = pcall(function()
	while shots < CFG.limit do
		folder:SetAttribute("stage", "fetch " .. idx)
		local res = HS:JSONDecode(HS:GetAsync(("%s/samples?start=%d&n=%d"):format(CFG.server, idx, 400)))
		idx = res.next
		for _, s in ipairs(res.samples) do
			if folder:GetAttribute("stop") or shots >= CFG.limit then return end
			local pos
			if s.kind == "neg" then
				local hit = workspace:Raycast(Vector3.new(s.x, 1500, s.z), Vector3.new(0, -3000, 0), rayParams)
				if hit then pos = hit.Position end
			else
				pos = Vector3.new(s.x, s.y, s.z)
			end
			if pos then
				local cave = inCave(pos + Vector3.new(0, 4, 0))
				local night = s.cam.clock < 6.5 or s.cam.clock > 18
				local lamps = cave or (night and s.cam.lamps) or (not night and not s.cam.lamps)
				folder:SetAttribute("stage", "place " .. s.id)
				local v, base, seatCF, toggled = placeVehicle(s.cam.vehicle, pos, s.yaw, lamps)
				if s.cam.first and driver then driver:PivotTo(PARK) end -- Roblox hides your own character in first person
				folder:SetAttribute("stage", "pose " .. s.id)
				local cf = poseCamera(s, base, seatCF)
				if cf == nil or cf.Position ~= cf.Position then
					folder:SetAttribute("skipped", (folder:GetAttribute("skipped") or 0) + 1)
					continue
				end
				folder:SetAttribute("stage", "light " .. s.id)
				local lightChanged = applyLighting(pos + Vector3.new(0, 4, 0), s.cam.clock) -- the game switches lighting by player region, not camera
				folder:SetAttribute("stage", "cam " .. s.id)
				cam.CameraType = Enum.CameraType.Scriptable
				cam.FieldOfView = fov
				cam.CFrame = cf
				cam.Focus = CFrame.new(base.Position + Vector3.new(0, 3, 0)) -- lighting is computed around Camera.Focus
				setMarker(s.id, cf)
				local switched = s.cam.vehicle ~= prevVehicle
				prevVehicle = s.cam.vehicle
				local far = (cf.Position - prevPos).Magnitude > 120 or toggled or switched
				prevPos = cf.Position
				if switched then task.wait(CFG.switchWait) end -- lamps teleported from the parking spot need time to light
				if lightChanged then
					task.wait(CFG.lightWarmup) -- Studio rebuilds lighting for seconds after a Lighting change
				end
				waitFrames(far and CFG.farFrames or CFG.settleFrames)
				folder:SetAttribute("stage", "check " .. s.id)
				local tries = 0
				local accepted = false
				while true do
					if (cam.CFrame.Position - cf.Position).Magnitude > 0.05 or cam.CameraType ~= Enum.CameraType.Scriptable
						or (cam.Focus.Position - base.Position).Magnitude > 10 then
						cam.CameraType = Enum.CameraType.Scriptable -- something moved the camera under us
						cam.CFrame = cf
						cam.Focus = CFrame.new(base.Position + Vector3.new(0, 3, 0))
						waitFrames(CFG.settleFrames)
					end
					local okc, rc = pcall(function()
						return HS:PostAsync(CFG.server .. "/check", HS:JSONEncode({ id = s.id }), Enum.HttpContentType.ApplicationJson)
					end)
					if okc and HS:JSONDecode(rc).ok then accepted = true; break end
					tries += 1
					if folder:GetAttribute("stop") then error("stopped") end
					if tries > 60 then -- camera stuck in geometry or similar: skip this sample
						folder:SetAttribute("skipped", (folder:GetAttribute("skipped") or 0) + 1)
						prevPos = Vector3.new(1e6, 0, 0)
						break
					end
					waitFrames(tries > 20 and 10 or 2)
				end
				if accepted then post("/shot", {
					id = s.id, kind = s.kind, cam = { cf:GetComponents() }, fov = fov,
					car = { pos.X, pos.Y, pos.Z, s.yaw }, vehicle = s.cam.vehicle, clock = s.cam.clock,
					first = s.cam.first, lamps = lamps, cave = cave,
				}) end
				shots += 1
			end
		end
		if idx >= res.total then break end
	end
end)
if not CFG.keep then restore() end
print(("[NavCapture] finished: %d shots, ok=%s %s"):format(shots, tostring(ok), tostring(err)))
