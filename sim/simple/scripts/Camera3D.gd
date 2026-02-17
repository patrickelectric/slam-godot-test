extends Camera3D

const screenshot_path = "res://screenshots/"

func _ready():
	if not OS.get_environment("GENERATE_TESTS").is_empty():
		await take_screenshots()
		get_tree().quit()

func calculate_camera_matrix():
	var viewport_size = get_viewport().get_visible_rect().size
	var fov_rad = deg_to_rad(get_fov())
	# get_fov() returns the vertical FOV.  The Godot renderer maps the
	# vertical FOV to the viewport height and stretches horizontally by
	# aspect ratio, so the true pinhole focal length is the same for both
	# axes: f = height / (2 * tan(vfov / 2)).
	var focal_length = viewport_size.y / (2.0 * tan(fov_rad / 2.0))

	var center_x = viewport_size.x / 2.0
	var center_y = viewport_size.y / 2.0

	var camera_matrix = PackedFloat32Array([
		focal_length, 0.0, center_x,
		0.0, focal_length, center_y,
		0.0, 0.0, 1.0
	])
	return camera_matrix

func take_screenshot(step: int):
	var image = get_viewport().get_texture().get_image()
	var file_name = "world_%d" % step
	var file_path = screenshot_path + file_name
	image.save_png(file_path + ".png")
	generate_json(file_path)

func take_chess_screenshot(step: int):
	var image = get_viewport().get_texture().get_image()
	var file_name = "chess_%d" % step
	var file_path = screenshot_path + file_name
	image.save_png(file_path + ".png")
	generate_json(file_path, false)

func take_screenshots():
	var dir = DirAccess.open("res://")
	if not dir.dir_exists(screenshot_path):
		dir.make_dir_recursive(screenshot_path)

	# --- World screenshots (ArUco tags) ---
	# Reset to known starting pose: origin, looking along -Z
	transform = Transform3D.IDENTITY
	position = Vector3(0, 0, 1)

	for step in range(4):
		await get_tree().create_timer(0.5).timeout
		take_screenshot(step)
		position.x += 1

	# --- Chessboard screenshots with varied position, angle and distance ---
	# The chessboard mesh is centred at (0, 5, 0) in the XY-plane, facing +Z.
	#
	# Good calibration needs three kinds of variety across the image set:
	#   1. Board at different (u,v) positions in the frame
	#   2. Board at different scales  (camera distance)
	#   3. Board at different orientations  (camera tilt / roll)
	#
	# Strategy: place the camera on the +Z side with a small lateral offset
	# (creates viewing-angle variety), then aim at a gaze target that moves
	# INDEPENDENTLY around the board centre (shifts the board around in the
	# image frame).  Distance and roll are also varied.
	var board_center = Vector3(0.0, 5.0, 0.0)

	for step in range(100):
		var col = step % 10
		var row = int(step / 10)
		var t_col = float(col) / 9.0   # 0 .. 1
		var t_row = float(row) / 9.0   # 0 .. 1

		# --- camera position ---
		# Distance from board: 0.30 m  (close)  to 0.55 m  (far)
		var dist = 0.30 + 0.25 * t_row

		# Small lateral offset from board normal (creates tilt angle)
		var cam_off_x = lerpf(-0.10, 0.10, t_col)
		var cam_off_y = lerpf(-0.07, 0.07, t_row)
		position = board_center + Vector3(cam_off_x, cam_off_y, dist)

		# --- gaze target (independent from camera position) ---
		# Offsets with prime-period sines so the pattern doesn't align
		# with the row/col grid.  This shifts the board around in the
		# image frame: when gaze is LEFT of board centre the board
		# appears to the RIGHT in the image, etc.
		var gaze_off_x = 0.12 * sin(2.0 * PI * float(step) / 11.0)
		var gaze_off_y = 0.08 * sin(2.0 * PI * float(step) / 7.0)
		var look_target = board_center + Vector3(gaze_off_x, gaze_off_y, 0.0)

		# Deterministic roll via a tilted up-vector (prime period)
		var roll_angle = deg_to_rad(15.0 * sin(2.0 * PI * float(step) / 23.0))
		var up = Vector3(sin(roll_angle), cos(roll_angle), 0.0)

		look_at(look_target, up)

		await get_tree().create_timer(0.1).timeout
		take_chess_screenshot(step)

func generate_json(path: String, do_tags = true):
	var viewport_size = get_viewport().get_visible_rect().size
	var source = {
		"id": path.get_file(),
		"resolution": {
			"width": viewport_size.x,
			"height": viewport_size.y
		},
		"calibration_matrix": [[],[],[]]
	}
	var calibration_matrix = calculate_camera_matrix()
	for i in range(3):
		source.calibration_matrix[i] = [calibration_matrix[i*3 + 0], calibration_matrix[i*3 + 1], calibration_matrix[i*3 + 2]]

	var save_file = FileAccess.open(path + "_camera.json", FileAccess.WRITE)
	save_file.store_line(JSON.stringify(source))

	save_file = FileAccess.open(path + "_source.json", FileAccess.WRITE)
	save_file.store_line(JSON.stringify({
		"position": from_vector3_to_json(position),
		"rotation": from_vector3_to_json(rotation),
	}))

	if not do_tags:
		return

	var tags = {
		"tags": []
	}

	for root_kids in get_node("/root").get_children(true):
		for tag in root_kids.get_children(true):
			if not tag.name.to_lower().begins_with("aruco_"):
				continue
			var sprite: MeshInstance3D = tag
			var tag_json = {
				"id": sprite.get_meta("id"),
				"position": from_vector3_to_json(sprite.position),
				"rotation": from_vector3_to_json(sprite.rotation),
				"size_m": sprite.get_meta("size_m"),
			}
			tags["tags"].push_front(tag_json)

	save_file = FileAccess.open(path + "_tags.json", FileAccess.WRITE)
	save_file.store_line(JSON.stringify(tags))

func from_vector3_to_json(from: Vector3):
	return {
		"x": from.x,
		"y": from.y,
		"z": from.z,
	}

# Sensitivity settings for mouse and keyboard inputs
var move_speed: float = 5.0

var rot_x = 0
var rot_y = 0

var LOOKAROUND_SPEED = -0.001

func _input(event):
	if event is InputEventMouseMotion:
		# modify accumulated mouse rotation
		rot_x += event.relative.x * LOOKAROUND_SPEED
		rot_y += event.relative.y * LOOKAROUND_SPEED
		transform.basis = Basis() # reset rotation
		rotate_object_local(Vector3(0, 1, 0), rot_x) # first rotate in Y
		rotate_object_local(Vector3(1, 0, 0), rot_y) # then rotate in X

func _process(delta: float) -> void:
	var positionLabel: Label = get_node("positionLabel")
	var rotation_deg = [rad_to_deg(rotation.x), rad_to_deg(rotation.y), rad_to_deg(rotation.z)]
	var text = "Coord: %.1f %.1f %.1f (%.1f, %.1f, %.1f)" % [position.x, position.y, position.z, rotation_deg[0], rotation_deg[1], rotation_deg[2]]
	positionLabel.set_text(text)


	# Handle keyboard input for camera movement
	var direction = Vector3.ZERO

	if Input.is_action_pressed("ui_up"):
		direction -= transform.basis.z
	if Input.is_action_pressed("ui_down"):
		direction += transform.basis.z
	if Input.is_action_pressed("ui_left"):
		direction -= transform.basis.x
	if Input.is_action_pressed("ui_right"):
		direction += transform.basis.x
	if Input.is_action_pressed("up"):
		direction += transform.basis.y
	if Input.is_action_pressed("down"):
		direction -= transform.basis.y

	# Normalize the direction vector
	direction = direction.normalized()

	# Move the camera
	position += direction * move_speed * delta

func _unhandled_input(event: InputEvent) -> void:
	if event is InputEventMouseMotion:
		Input.set_mouse_mode(Input.MOUSE_MODE_CAPTURED)
