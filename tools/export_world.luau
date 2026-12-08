--[[ Export the Lumberland map for the overlay: every static part (for the 3D model the camera is lined up against
and for the top-down map), plus the ferry routes, store and region boxes.

Run in Studio's command bar (Edit mode, HttpService enabled) with a receiver listening on SERVER that saves each
POST body to <path>.json; then: python tools/build_world.py <that folder>
Never save the place afterwards.
]]
local HS = game:GetService("HttpService")
local SERVER = "http://127.0.0.1:8767"
local CHUNK = 1000

local function skip(d)
	-- moving / spawned / per-player things: not part of the map
	local p = d.Parent
	while p and p ~= workspace do
		if p:FindFirstChildOfClass("Humanoid") then return true end
		local n = p.Name
		if n == "ShopItems" or n == "LogModels" or n == "PlayerModels" or n == "Effects" then return true end
		if n == "Ferry" and p.Parent and p.Parent.Name == "Ferry" then return true end   -- the boat itself
		p = p.Parent
	end
	return false
end

local function topOf(d)
	local p = d
	while p.Parent and p.Parent ~= workspace do p = p.Parent end
	return p.Name
end

local parts = {}
for _, d in ipairs(workspace:GetDescendants()) do
	if d:IsA("BasePart") and not d:IsA("Terrain") and not skip(d) then
		local cf = d.CFrame
		local shape = d.ClassName
		if d:IsA("Part") then shape = d.Shape.Name end
		table.insert(parts, {
			path = d:GetFullName(), c = d.ClassName, shape = shape, top = topOf(d),
			cf = { cf:GetComponents() }, s = { d.Size.X, d.Size.Y, d.Size.Z },
			col = { d.Color.R, d.Color.G, d.Color.B }, m = d.Material.Name, t = d.Transparency, cc = d.CanCollide,
		})
	end
end

local function post(name, tbl)
	HS:PostAsync(SERVER .. "/" .. name, HS:JSONEncode(tbl), Enum.HttpContentType.ApplicationJson)
end

local n = 0
for i = 1, #parts, CHUNK do
	local chunk = {}
	for j = i, math.min(i + CHUNK - 1, #parts) do table.insert(chunk, parts[j]) end
	n += 1
	post("parts_" .. n, chunk)
	task.wait()
end

local function box(m)
	local cf, sz = m:GetBoundingBox()
	return { c = { cf.X, cf.Y, cf.Z }, s = { sz.X, sz.Y, sz.Z } }
end
local meta = { stores = {}, regions = {}, ferry = {} }
for _, s in ipairs(workspace.Stores:GetChildren()) do
	if s:IsA("Model") then meta.stores[s.Name] = box(s) end
end
for _, r in ipairs(workspace:GetChildren()) do
	if r.Name:match("^Region_") then
		local mn, mx = Vector3.new(1e9, 1e9, 1e9), Vector3.new(-1e9, -1e9, -1e9)
		for _, d in ipairs(r:GetDescendants()) do
			if d:IsA("BasePart") then mn = mn:Min(d.Position); mx = mx:Max(d.Position) end
		end
		meta.regions[r.Name] = { mn = { mn.X, mn.Y, mn.Z }, mx = { mx.X, mx.Y, mx.Z } }
	end
end
for _, trip in ipairs({ "TripOver", "TripBack" }) do
	local m = workspace.Ferry:FindFirstChild(trip)
	if m then
		local pts = {}
		for _, d in ipairs(m:GetChildren()) do
			if d:IsA("BasePart") then table.insert(pts, { name = d.Name, p = { d.Position.X, d.Position.Y, d.Position.Z } }) end
		end
		meta.ferry[trip] = pts
	end
end
local boat = workspace.Ferry:FindFirstChild("Ferry")
if boat then meta.ferry.boat = box(boat) end
for _, d in ipairs(workspace:GetDescendants()) do
end
post("meta", meta)
return #parts .. " parts in " .. n .. " chunks"
