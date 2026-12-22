#include "voxel_terrain.h"

const void *vwc_set_prepared_jolt(const void *p_data);
#include "../voxel_viewer.h"

#include <algorithm>
#include <limits>
#include "../../constants/voxel_constants.h"
#include "../../constants/voxel_string_names.h"
#include "../../edition/voxel_tool_terrain.h"
#include "../../engine/buffered_task_scheduler.h"
#include "../../engine/voxel_engine.h"
#include "../../engine/voxel_engine_updater.h"
#include "../../generators/generate_block_task.h"
#include "../../generators/voxel_generator_script.h"
#include "../../meshers/blocky/voxel_mesher_blocky.h"
#include "../../meshers/mesh_block_task.h"
#include "../../storage/voxel_buffer_gd.h"
#include "../../storage/voxel_data.h"
#include "../../streams/load_block_data_task.h"
#include "../../streams/save_block_data_task.h"
#include "../../util/containers/container_funcs.h"
#include "../../util/godot/classes/base_material_3d.h" // For property hint in release mode in GDExtension...
#include "../../util/godot/classes/concave_polygon_shape_3d.h"
#include "../../util/godot/classes/engine.h"
#include "../../util/godot/classes/mesh_instance_3d.h"
#include "../../util/godot/classes/multiplayer_api.h"
#include "../../util/godot/classes/multiplayer_peer.h"
#include "../../util/godot/classes/scene_tree.h"
#include "../../util/godot/classes/script.h"
#include "../../util/godot/classes/shader_material.h"
#include "../../util/godot/core/array.h"
#include "../../util/godot/core/string.h"
#include "../../util/godot/core/typed_array.h"
#include "../../util/macros.h"
#include "../../util/math/conv.h"
#include "../../util/profiling.h"
#include "../../util/profiling_clock.h"
#include "../../util/string/format.h"
#include "../../util/tasks/async_dependency_tracker.h"
#include "../voxel_data_block_enter_info.h"
#include "../voxel_save_completion_tracker.h"
#include "voxel_terrain_multiplayer_synchronizer.h"

#ifdef TOOLS_ENABLED
#include "../../meshers/transvoxel/voxel_mesher_transvoxel.h"
#endif

#ifdef VOXEL_ENABLE_INSTANCER
#include "../instancing/voxel_instancer.h"
#endif

namespace zylann::voxel {

VoxelTerrain::VoxelTerrain() {
	// Note: don't do anything heavy in the constructor.
	// Godot may create and destroy dozens of instances of all node types on startup,
	// due to how ClassDB gets its default values.

	set_notify_transform(true);

	_data = make_shared_instance<VoxelData>();

	// TODO Should it actually be finite for better discovery?
	// Infinite by default
	_data->set_bounds(Box3i::from_center_extents(Vector3i(), Vector3iUtil::create(constants::MAX_VOLUME_EXTENT)));

	_streaming_dependency = make_shared_instance<StreamingDependency>();
	_meshing_dependency = make_shared_instance<MeshingDependency>();

	struct ApplyMeshUpdateTask : public ITimeSpreadTask {
		void run(TimeSpreadTaskContext &ctx) override {
			if (!VoxelEngine::get_singleton().is_volume_valid(volume_id)) {
				// The node can have been destroyed while this task was still pending
				ZN_PRINT_VERBOSE("Cancelling ApplyMeshUpdateTask, volume_id is invalid");
				return;
			}
			const ProfilingClock clock;
			const uint64_t waited_us = clock.time_before - queued_at_us;
			self->_stats.time_mesh_queue_wait_total_us += waited_us;
			++self->_stats.mesh_tasks_applied_total;
			self->_stats.mesh_queue_wait_max_since_start_us =
					math::max(self->_stats.mesh_queue_wait_max_since_start_us, waited_us);
			self->apply_mesh_update(data);
			self->_stats.time_apply_mesh_total_us += clock.get_elapsed_microseconds();
		}
		VolumeID volume_id;
		VoxelTerrain *self = nullptr;
		VoxelEngine::BlockMeshOutput data;
		uint64_t queued_at_us = 0;
	};
	struct ApplyDataUpdateTask : public ITimeSpreadTask {
		void run(TimeSpreadTaskContext &ctx) override {
			if (!VoxelEngine::get_singleton().is_volume_valid(volume_id) ||
					self->_streaming_dependency != dependency.lock()) {
				return;
			}
			const auto it = self->_loading_blocks.find(data.position);
			if (it != self->_loading_blocks.end() && it->second.request_id == request_id) {
				self->apply_data_block_response_timed(data);
			}
		}
		VolumeID volume_id;
		VoxelTerrain *self;
		std::weak_ptr<StreamingDependency> dependency;
		VoxelEngine::BlockDataOutput data;
		uint64_t request_id;
	};

	// Mesh updates are spread over frames by scheduling them in a task runner of VoxelEngine,
	// but instead of using a reception buffer we use a callback,
	// because this kind of task scheduling would otherwise delay the update by 1 frame
	VoxelEngine::VolumeCallbacks callbacks;
	callbacks.data = this;
	callbacks.has_collision_work = [](void *cb_data) {
		return !static_cast<VoxelTerrain *>(cb_data)->_pending_collisions.empty();
	};
	callbacks.apply_collisions = [](void *cb_data, uint64_t budget_us) {
		static_cast<VoxelTerrain *>(cb_data)->process_collision_queue(budget_us);
	};
	callbacks.mesh_output_callback = [](void *cb_data, VoxelEngine::BlockMeshOutput &ob) {
		VoxelTerrain *self = reinterpret_cast<VoxelTerrain *>(cb_data);
		ApplyMeshUpdateTask *task = ZN_NEW(ApplyMeshUpdateTask);
		task->volume_id = self->_volume_id;
		task->self = self;
		task->data = std::move(ob);
		task->queued_at_us = Time::get_singleton()->get_ticks_usec();
		VoxelEngine::get_singleton().push_main_thread_time_spread_task(task);
	};
	callbacks.data_output_callback = [](void *cb_data, VoxelEngine::BlockDataOutput &ob) {
		VoxelTerrain *self = reinterpret_cast<VoxelTerrain *>(cb_data);
		if (!self->_data_block_apply_budget_enabled || ob.type == VoxelEngine::BlockDataOutput::TYPE_SAVED) {
			self->apply_data_block_response_timed(ob);
			return;
		}
		const auto it = self->_loading_blocks.find(ob.position);
		if (it == self->_loading_blocks.end()) {
			if (!ob.dropped) {
				++self->_stats.dropped_block_loads;
			}
			return;
		}
		ApplyDataUpdateTask *task = ZN_NEW(ApplyDataUpdateTask);
		task->volume_id = self->_volume_id;
		task->self = self;
		task->dependency = self->_streaming_dependency;
		task->request_id = it->second.request_id;
		task->data = std::move(ob);
		VoxelEngine::get_singleton().push_main_thread_data_apply_task(task);
	};

	_volume_id = VoxelEngine::get_singleton().add_volume(callbacks);

	// TODO Can't setup a default mesher anymore due to a Godot 4 warning...
	// For ease of use in editor
	// Ref<VoxelMesherBlocky> default_mesher;
	// default_mesher.instantiate();
	// _mesher = default_mesher;
}

VoxelTerrain::~VoxelTerrain() {
	ZN_PRINT_VERBOSE("Destroying VoxelTerrain");
	_streaming_dependency->valid = false;
	_meshing_dependency->valid = false;
	VoxelEngine::get_singleton().remove_volume(_volume_id);
}

void VoxelTerrain::set_material_override(Ref<Material> material) {
	if (_material_override == material) {
		return;
	}
	_material_override = material;
	_mesh_map.for_each_block([material](VoxelMeshBlockVT &block) { //
		block.set_material_override(material);
	});
}

Ref<Material> VoxelTerrain::get_material_override() const {
	return _material_override;
}

#ifdef VOXEL_ENABLE_GPU
void VoxelTerrain::set_generator_use_gpu(bool enabled) {
	_generator_use_gpu = enabled;
}

bool VoxelTerrain::get_generator_use_gpu() const {
	return _generator_use_gpu;
}
#endif

VoxelData &VoxelTerrain::get_storage() const {
	ZN_ASSERT(_data != nullptr);
	return *_data;
}

void VoxelTerrain::set_stream(Ref<VoxelStream> p_stream) {
	if (p_stream == get_stream()) {
		return;
	}

	_data->set_stream(p_stream);

	StreamingDependency::reset(_streaming_dependency, p_stream, get_generator());

	_on_stream_params_changed();
}

Ref<VoxelStream> VoxelTerrain::get_stream() const {
	return _data->get_stream();
}

void VoxelTerrain::set_generator(Ref<VoxelGenerator> p_generator) {
	if (p_generator == get_generator()) {
		return;
	}

	Ref<VoxelGenerator> prev_generator = get_generator();
	if (prev_generator.is_valid()) {
		prev_generator->clear_cache();
		// TODO if we were to share this generator on multiple terrains, cache should not be entirely cleared. Instead,
		// we should just remove the area from all paired viewers.
	}

	_data->set_generator(p_generator);

	MeshingDependency::reset(_meshing_dependency, _mesher, p_generator);
	StreamingDependency::reset(_streaming_dependency, get_stream(), p_generator);

	_on_stream_params_changed();
}

Ref<VoxelGenerator> VoxelTerrain::get_generator() const {
	return _data->get_generator();
}

// void VoxelTerrain::_set_block_size_po2(int p_block_size_po2) {
// 	_data_map.create(0);
// }

unsigned int VoxelTerrain::get_data_block_size_pow2() const {
	return _data->get_block_size_po2();
}

unsigned int VoxelTerrain::get_mesh_block_size_pow2() const {
	return _mesh_block_size_po2;
}

void VoxelTerrain::set_mesh_block_size(unsigned int mesh_block_size) {
	mesh_block_size = math::clamp(mesh_block_size, get_data_block_size(), constants::MAX_BLOCK_SIZE);

	unsigned int po2;
	switch (mesh_block_size) {
		case 16:
			po2 = 4;
			break;
		case 32:
			po2 = 5;
			break;
		default:
			mesh_block_size = 16;
			po2 = 4;
			break;
	}
	if (mesh_block_size == get_mesh_block_size()) {
		return;
	}

	_mesh_block_size_po2 = po2;

	// Unload all mesh blocks regardless of refcount
	clear_mesh_map();

	// Make paired viewers re-view the new meshable area
	for (unsigned int i = 0; i < _paired_viewers.size(); ++i) {
		PairedViewer &viewer = _paired_viewers[i];
		// Resetting both because it's a re-initialization.
		// We could also be doing that before or after their are shifted.
		viewer.state.mesh_box = Box3i();
		viewer.prev_state.mesh_box = Box3i();
		viewer.state.collision_box = Box3i();
		viewer.prev_state.collision_box = Box3i();
	}

#ifdef VOXEL_ENABLE_INSTANCER
	// Doing this after because `on_mesh_block_exit` may use the old size
	if (_instancer != nullptr) {
		_instancer->set_mesh_block_size_po2(po2);
	}
#endif

	// VoxelEngine::get_singleton().set_volume_render_block_size(_volume_id, mesh_block_size);

	// No update on bounds because we can support a mismatch, as long as it is a multiple of data block size
	// set_bounds(_bounds_in_voxels);
}

void VoxelTerrain::restart_stream() {
	_on_stream_params_changed();
}

void VoxelTerrain::_on_stream_params_changed() {
	stop_streamer();
	stop_updater();

	// if (_stream.is_valid()) {
	// 	const int stream_block_size_po2 = _stream->get_block_size_po2();
	// 	_set_block_size_po2(stream_block_size_po2);
	// }

	// The whole map might change, so regenerate it
	reset_map();

	_data->set_format(get_internal_format());

	if (((get_stream().is_valid() && get_stream()->is_runnable()) ||
		 (get_generator().is_valid() && get_generator()->is_runnable()))) {
		start_streamer();
		start_updater();
	}

	update_configuration_warnings();
}

void VoxelTerrain::_on_gi_mode_changed() {
	const GeometryInstance3D::GIMode gi_mode = get_gi_mode();
	_mesh_map.for_each_block([gi_mode](VoxelMeshBlockVT &block) { //
		block.set_gi_mode(gi_mode);
	});
}

void VoxelTerrain::_on_shadow_casting_changed() {
	const RenderingServerEnums::ShadowCastingSetting mode =
			RenderingServerEnums::ShadowCastingSetting(get_shadow_casting());
	_mesh_map.for_each_block([mode](VoxelMeshBlockVT &block) { //
		block.set_shadow_casting(mode);
	});
}

void VoxelTerrain::_on_render_layers_mask_changed() {
	const int mask = get_render_layers_mask();
	_mesh_map.for_each_block([mask](VoxelMeshBlockVT &block) { //
		block.set_render_layers_mask(mask);
	});
}

Ref<VoxelMesher> VoxelTerrain::get_mesher() const {
	return _mesher;
}

void VoxelTerrain::set_mesher(Ref<VoxelMesher> mesher) {
	if (mesher == _mesher) {
		return;
	}

	_mesher = mesher;

	MeshingDependency::reset(_meshing_dependency, _mesher, get_generator());

	stop_updater();

	if (_mesher.is_valid()) {
		start_updater();
		// Voxel appearance might completely change
		remesh_all_blocks();
	}

	update_configuration_warnings();
}

void VoxelTerrain::get_viewers_in_area(StdVector<ViewerID> &out_viewer_ids, Box3i voxel_box) const {
	const Box3i block_box = voxel_box.downscaled(get_data_block_size());

	for (auto it = _paired_viewers.begin(); it != _paired_viewers.end(); ++it) {
		const PairedViewer &viewer = *it;

		if (viewer.state.data_box.intersects(block_box)) {
			out_viewer_ids.push_back(viewer.id);
		}
	}
}

void VoxelTerrain::set_generate_collisions(bool enabled) {
	if (_generate_collisions == enabled) {
		return;
	}
	_generate_collisions = enabled;
	_pending_collisions.clear();
	_stats.collision_oldest_pending_us = 0;
	_mesh_map.for_each_block([this, enabled](VoxelMeshBlockVT &block) {
		block.collision_payload_current = false;
		block.collision_ready = false;
		if (enabled) {
			try_schedule_mesh_update(block);
		} else {
			block.drop_collision();
			block.set_collision_enabled(false);
		}
	});
}

void VoxelTerrain::set_collision_view_distance(int distance) {
	ERR_FAIL_COND(distance < 0);
	_collision_view_distance = distance;
}

int VoxelTerrain::get_collision_view_distance() const {
	return _collision_view_distance;
}

void VoxelTerrain::set_collision_submission_budget_enabled(bool enabled) {
	_collision_submission_budget_enabled = enabled;
}

bool VoxelTerrain::is_collision_submission_budget_enabled() const {
	return _collision_submission_budget_enabled;
}

void VoxelTerrain::set_collision_layer(int layer) {
	_collision_layer = layer;
	_mesh_map.for_each_block([layer](VoxelMeshBlockVT &block) { //
		block.set_collision_layer(layer);
	});
}

int VoxelTerrain::get_collision_layer() const {
	return _collision_layer;
}

void VoxelTerrain::set_collision_mask(int mask) {
	_collision_mask = mask;
	_mesh_map.for_each_block([mask](VoxelMeshBlockVT &block) { //
		block.set_collision_mask(mask);
	});
}

int VoxelTerrain::get_collision_mask() const {
	return _collision_mask;
}

void VoxelTerrain::set_collision_margin(float margin) {
	_collision_margin = margin;
	_mesh_map.for_each_block([margin](VoxelMeshBlockVT &block) { //
		block.set_collision_margin(margin);
	});
}

float VoxelTerrain::get_collision_margin() const {
	return _collision_margin;
}

int VoxelTerrain::get_max_view_distance() const {
	return _max_view_distance_voxels;
}

void VoxelTerrain::set_authoring_viewer(VoxelViewer *viewer) {
	if (viewer == nullptr) {
		_has_authoring_viewer = false;
		return;
	}
	ERR_FAIL_COND(!Engine::get_singleton()->is_editor_hint());
	ERR_FAIL_COND(!viewer->is_inside_tree() || !viewer->is_enabled_in_editor());
	ERR_FAIL_COND(!VoxelEngine::get_singleton().viewer_exists(viewer->get_viewer_id()));
	_authoring_viewer_id = viewer->get_viewer_id();
	_has_authoring_viewer = true;
}

void VoxelTerrain::set_max_view_distance(int distance_in_voxels) {
	ERR_FAIL_COND(distance_in_voxels < 0);
	_max_view_distance_voxels = distance_in_voxels;

#ifdef VOXEL_ENABLE_INSTANCER
	if (_instancer != nullptr) {
		_instancer->update_mesh_lod_distances_from_parent();
	}
#endif
}

void VoxelTerrain::set_block_enter_notification_enabled(bool enable) {
	_block_enter_notification_enabled = enable;

	if (enable == false) {
		for (auto it = _loading_blocks.begin(); it != _loading_blocks.end(); ++it) {
			LoadingBlock &lb = it->second;
			lb.viewers_to_notify.clear();
		}
	}
}

bool VoxelTerrain::is_block_enter_notification_enabled() const {
	return _block_enter_notification_enabled;
}

void VoxelTerrain::set_area_edit_notification_enabled(bool enable) {
	_area_edit_notification_enabled = enable;
}

bool VoxelTerrain::is_area_edit_notification_enabled() const {
	return _area_edit_notification_enabled;
}

void VoxelTerrain::set_automatic_loading_enabled(bool enable) {
	_automatic_loading_enabled = enable;
}

bool VoxelTerrain::is_automatic_loading_enabled() const {
	return _automatic_loading_enabled;
}

void VoxelTerrain::try_schedule_mesh_update(VoxelMeshBlockVT &mesh_block) {
	ZN_PROFILE_SCOPE();
	if (_mesher.is_null() || mesh_block.is_in_update_list || mesh_block.pending_mesh_revision != 0) {
		// Already in the list
		return;
	}
	const bool needs_visual = mesh_block.mesh_viewers.get() > 0 && !mesh_block.visual_current;
	const bool needs_collision = _generate_collisions && mesh_block.collision_viewers.get() > 0 &&
			!mesh_block.collision_payload_current;
	if (!needs_visual && !needs_collision) {
		return;
	}

	const int render_to_data_factor = get_mesh_block_size() / get_data_block_size();

	const Box3i data_box =
			Box3i(mesh_block.position * render_to_data_factor, Vector3iUtil::create(render_to_data_factor)).padded(1);

	// If we get an empty box at this point, something is wrong with the caller
	ZN_ASSERT_RETURN(!data_box.is_empty());

	const bool data_available = _data->has_all_blocks_in_area(data_box, 0);

	if (data_available) {
		mesh_block.is_in_update_list = true;
		_blocks_pending_update.push_back(mesh_block.position);
	}
}

void VoxelTerrain::invalidate_block_mesh(VoxelMeshBlockVT &block, bool edited) {
	block.mesh_revision = ++_next_mesh_revision;
	block.visual_current = false;
	block.collision_payload_current = false;
	block.collision_ready = false;
	block.collision_edit_priority |= edited;
	_pending_collisions.erase(block.position);
	try_schedule_mesh_update(block);
}

void VoxelTerrain::view_mesh_block(Vector3i bpos, bool mesh_flag, bool collision_flag) {
	if (mesh_flag == false && collision_flag == false) {
		// Why even call the function?
		return;
	}

	VoxelMeshBlockVT *block = _mesh_map.get_block(bpos);

	if (block == nullptr) {
		// Create if not found
		block = ZN_NEW(VoxelMeshBlockVT(bpos, get_mesh_block_size()));
		block->mesh_revision = ++_next_mesh_revision;
		block->set_world(get_world_3d());
		_mesh_map.set_block(bpos, block);
	}
	CRASH_COND(block == nullptr);

	if (mesh_flag) {
		block->mesh_viewers.add();
	}
	if (collision_flag) {
		block->collision_viewers.add();
	}

	try_schedule_mesh_update(*block);
}

void VoxelTerrain::unview_mesh_block(Vector3i bpos, bool mesh_flag, bool collision_flag) {
	VoxelMeshBlockVT *block = _mesh_map.get_block(bpos);
	// Mesh blocks are created on first view call,
	// so that would mean we unview one without viewing it in the first place
	ERR_FAIL_COND(block == nullptr);

	if (mesh_flag) {
		block->mesh_viewers.remove();
		if (block->mesh_viewers.get() == 0) {
			const ProfilingClock clock;
			block->drop_mesh();
			block->set_visible(false);
			block->visual_current = false;
			if (block->visual_loaded) {
				block->visual_loaded = false;
				if (_visual_view_budget_enabled) {
					_visual_mesh_block_exits.push_back(bpos);
				}
			}
			_stats.time_detect_drop_mesh_us += clock.get_elapsed_microseconds();
		}
	}

	if (collision_flag) {
		block->collision_viewers.remove();
		if (block->collision_viewers.get() == 0) {
			const ProfilingClock clock;
			_pending_collisions.erase(bpos);
			block->drop_collision();
			block->set_collision_enabled(false);
			block->collision_payload_current = false;
			block->collision_ready = false;
			block->collision_edit_priority = false;
			const uint64_t elapsed = clock.get_elapsed_microseconds();
			_stats.time_detect_drop_collision_us += elapsed;
			_stats.time_release_collision_total_us += elapsed;
		}
	}

	if (block->mesh_viewers.get() == 0 && block->collision_viewers.get() == 0) {
		unload_mesh_block(bpos);
	}
}

void VoxelTerrain::unload_mesh_block(Vector3i bpos) {
	StdVector<Vector3i> &blocks_pending_update = _blocks_pending_update;

	bool was_loaded = false;
	_mesh_map.remove_block(bpos, [&blocks_pending_update, &was_loaded](const VoxelMeshBlockVT &block) {
		if (block.is_in_update_list) {
			// That block was in the list of blocks to update later in the process loop, we'll need to unregister
			// it. We expect that block to be in that list. If it isn't, something wrong happened with its state.
			ERR_FAIL_COND(!unordered_remove_value(blocks_pending_update, block.position));
		}
		was_loaded = block.is_loaded;
	});

#ifdef VOXEL_ENABLE_INSTANCER
	if (_instancer != nullptr) {
		_instancer->on_mesh_block_exit(bpos, 0);
	}
#endif

	// It's possible the block was added as the viewer moved, but did not have the time to receive its first mesh update
	if (was_loaded) {
		emit_mesh_block_exited(bpos);
	}
}

void VoxelTerrain::save_all_modified_blocks(bool with_copy, std::shared_ptr<AsyncDependencyTracker> tracker) {
	ZN_PROFILE_SCOPE();
	Ref<VoxelStream> stream = get_stream();
	ERR_FAIL_COND_MSG(stream.is_null(), "Attempting to save modified blocks, but there is no stream to save them to.");

	BufferedTaskScheduler &task_scheduler = BufferedTaskScheduler::get_for_current_thread();

	// That may cause a stutter, so should be used when the player won't notice
	_data->consume_all_modifications(_blocks_to_save, with_copy);

#ifdef VOXEL_ENABLE_INSTANCER
	if (stream.is_valid() && _instancer != nullptr && stream->supports_instance_blocks()) {
		_instancer->save_all_modified_blocks(task_scheduler, tracker, true);
	}
#endif

	consume_block_data_save_requests(
			task_scheduler,
			tracker,
			// Require all data we just gathered to be written to disk if the stream uses a cache. So if the
			// game crashes or gets killed after all tasks are done, data won't be lost.
			true
	);

	if (tracker != nullptr) {
		// Using buffered count instead of `_blocks_to_save` because it can also contain tasks from VoxelInstancer
		tracker->set_count(task_scheduler.get_io_count());
	}

	// Schedule all tasks
	task_scheduler.flush();
}

const VoxelTerrain::Stats &VoxelTerrain::get_stats() const {
	return _stats;
}

void VoxelTerrain::set_data_block_apply_budget_enabled(bool enabled) {
	_data_block_apply_budget_enabled = enabled;
}

bool VoxelTerrain::is_data_block_apply_budget_enabled() const {
	return _data_block_apply_budget_enabled;
}

Node3D *VoxelTerrain::convert_to_nodes(const BitField<NodeConversionFlags> flags) const {
	Node3D *root = memnew(Node3D);
	root->set_name(get_name());
	root->set_transform(get_transform());

	const GeometryInstance3D::GIMode gi_mode = get_gi_mode();
	const GeometryInstance3D::ShadowCastingSetting shadow_casting = get_shadow_casting();
	const int render_layers_mask = get_render_layers_mask();

	Ref<Material> non_shader_material = get_material_override();
	Ref<ShaderMaterial> shader_material = non_shader_material;
	if (shader_material.is_valid()) {
		non_shader_material = Ref<Material>();
	}

	const int block_size = get_mesh_block_size();

	_mesh_map.for_each_block(
			[root, flags, gi_mode, shadow_casting, render_layers_mask, non_shader_material, block_size](
					const VoxelMeshBlockVT &block
			) {
				if (!flags.has_flag(NODE_CONVERSION_INCLUDE_INVISIBLE_BLOCKS)) {
					if (!block.is_visible()) {
						return;
					}
				}
				Ref<Mesh> mesh = block.get_mesh();

				if (mesh.is_valid()) {
					MeshInstance3D *mi = memnew(MeshInstance3D);
					mi->set_name(String("Block_{0}_{1}_{2}")
										 .format(varray(block.position.x, block.position.y, block.position.z)));
					mi->set_mesh(mesh);
					const Transform3D transform(Basis(), Vector3(block.position * block_size));
					mi->set_transform(transform);
					mi->set_visible(block.is_visible());
					mi->set_gi_mode(gi_mode);
					mi->set_cast_shadows_setting(shadow_casting);
					mi->set_layer_mask(render_layers_mask);

					if (flags.has_flag(NODE_CONVERSION_INCLUDE_MATERIAL_OVERRIDES)) {
						if (non_shader_material.is_valid()) {
							mi->set_material_override(non_shader_material);
						}
					}

					root->add_child(mi);
				}
			}
	);

#ifdef VOXEL_ENABLE_INSTANCER
	if (flags.has_flag(NODE_CONVERSION_INCLUDE_INSTANCER) && _instancer != nullptr) {
		Node *instances_root = _instancer->convert_to_nodes(
				flags.has_flag(NODE_CONVERSION_INCLUDE_MATERIAL_OVERRIDES)
						? VoxelInstancer::NODE_CONVERSION_INCLUDE_MATERIAL_OVERRIDES
						: 0
		);
		if (instances_root != nullptr) {
			root->add_child(instances_root);
		}
	}
#endif

	return root;
}

#ifdef VOXEL_ENABLE_INSTANCER
void VoxelTerrain::set_instancer(VoxelInstancer *instancer) {
	if (_instancer != nullptr && instancer != nullptr) {
		ERR_FAIL_COND_MSG(_instancer != nullptr, "No more than one VoxelInstancer per terrain");
	}
	_instancer = instancer;
}
#endif

void VoxelTerrain::get_meshed_block_positions(StdVector<Vector3i> &out_positions) const {
	_mesh_map.for_each_block([&out_positions](const VoxelMeshBlock &mesh_block) {
		if (mesh_block.has_mesh()) {
			out_positions.push_back(mesh_block.position);
		}
	});
}

// This function is primarily intended for editor use cases at the moment.
// It will be slower than using the instancing generation events,
// because it has to query VisualServer, which then allocates and decodes vertex buffers (assuming they are cached).
Array VoxelTerrain::get_mesh_block_surface(Vector3i block_pos) const {
	ZN_PROFILE_SCOPE();

	Ref<Mesh> mesh;
	{
		const VoxelMeshBlockVT *block = _mesh_map.get_block(block_pos);
		if (block != nullptr) {
			mesh = block->get_mesh();
		}
	}

	if (mesh.is_valid()) {
		return mesh->surface_get_arrays(0);
	}

	return Array();
}

Dictionary VoxelTerrain::_b_get_statistics() const {
	Dictionary d;

	// Breakdown of time spent in _process
	d["time_detect_required_blocks"] = _stats.time_detect_required_blocks;
	d["time_request_blocks_to_load"] = _stats.time_request_blocks_to_load;
	d["time_process_load_responses"] = _stats.time_process_load_responses;
	d["time_request_blocks_to_update"] = _stats.time_request_blocks_to_update;

	d["dropped_block_loads"] = _stats.dropped_block_loads;
	d["dropped_block_meshs"] = _stats.dropped_block_meshs;
	d["updated_blocks"] = _stats.updated_blocks;
	d["tracked_mesh_blocks"] = _mesh_map.get_block_count();
	d["collision_surface_triangles_applied_total"] = _stats.collision_surface_triangles_applied_total;
	d["time_detect_pair_us"] = _stats.time_detect_pair_us;
	d["time_detect_data_us"] = _stats.time_detect_data_us;
	d["time_detect_mesh_view_us"] = _stats.time_detect_mesh_view_us;
	d["time_detect_mesh_unview_us"] = _stats.time_detect_mesh_unview_us;
	d["time_detect_drop_mesh_us"] = _stats.time_detect_drop_mesh_us;
	d["time_detect_drop_collision_us"] = _stats.time_detect_drop_collision_us;
	d["time_detect_exit_signal_us"] = _stats.time_detect_exit_signal_us;
	d["visual_view_steps"] = _stats.visual_view_steps;
	d["visual_view_pending_steps"] = _stats.visual_view_pending_steps;
	d["authoring_viewer"] = _has_authoring_viewer;
	d["paired_viewers"] = int(_paired_viewers.size());
	if (_has_authoring_viewer) {
		for (const PairedViewer &p : _paired_viewers) {
			if (p.id == _authoring_viewer_id) {
				d["authoring_horizontal_radius"] = p.state.horizontal_view_distance_voxels;
				d["authoring_vertical_radius"] = p.state.vertical_view_distance_voxels;
			}
		}
	}
	d["time_apply_data_total_us"] = _stats.time_apply_data_total_us;
	d["data_apply_max_result_us"] = _stats.data_apply_max_result_us;
	d["time_apply_mesh_total_us"] = _stats.time_apply_mesh_total_us;
	d["time_apply_mesh_visual_total_us"] = _stats.time_apply_mesh_visual_total_us;
	d["time_visual_prepare_total_us"] = _stats.time_visual_prepare_total_us;
	d["time_visual_material_total_us"] = _stats.time_visual_material_total_us;
	d["time_visual_attach_total_us"] = _stats.time_visual_attach_total_us;
	d["visual_threaded_total"] = _stats.visual_threaded_total;
	d["visual_fallback_total"] = _stats.visual_fallback_total;
	d["time_apply_mesh_collision_total_us"] = _stats.time_apply_mesh_collision_total_us;
	d["time_prepare_collision_faces_total_us"] = _stats.time_prepare_collision_faces_total_us;
	d["time_create_collision_resource_total_us"] = _stats.time_create_collision_resource_total_us;
	d["time_attach_collision_total_us"] = _stats.time_attach_collision_total_us;
	d["time_release_collision_total_us"] = _stats.time_release_collision_total_us;
	d["time_prioritize_collisions_total_us"] = _stats.time_prioritize_collisions_total_us;
	d["collision_commits_total"] = _stats.collision_commits_total;
	d["collision_only_mesh_tasks_total"] = _stats.collision_only_mesh_tasks_total;
	d["collision_wait_max_us"] = _stats.collision_wait_max_us;
	d["collision_commit_max_us"] = _stats.collision_commit_max_us;
	d["collision_queue_size"] = _pending_collisions.size();
	d["collision_oldest_pending_us"] = _pending_collisions.empty() ? uint64_t(0) : _stats.collision_oldest_pending_us;
	d["time_apply_enter_signal_total_us"] = _stats.time_apply_enter_signal_total_us;
	d["time_mesh_queue_wait_total_us"] = _stats.time_mesh_queue_wait_total_us;
	d["mesh_tasks_applied_total"] = _stats.mesh_tasks_applied_total;
	d["mesh_queue_wait_max_since_start_us"] = _stats.mesh_queue_wait_max_since_start_us;

	return d;
}

void VoxelTerrain::start_updater() {
	Ref<VoxelMesherBlocky> blocky_mesher = _mesher;
	if (blocky_mesher.is_valid()) {
		Ref<VoxelBlockyLibraryBase> library = blocky_mesher->get_library();
		if (library.is_valid()) {
			// TODO Any way to execute this function just after the TRES resource loader has finished to load?
			// VoxelBlockyLibrary should be baked ahead of time, like MeshLibrary
			library->bake();
		}
	}

	// VoxelEngine::get_singleton().set_volume_mesher(_volume_id, _mesher);
}

void VoxelTerrain::stop_updater() {
	// Invalidate pending tasks
	MeshingDependency::reset(_meshing_dependency, _mesher, get_generator());

	// VoxelEngine::get_singleton().set_volume_mesher(_volume_id, Ref<VoxelMesher>());

	// TODO We can still receive a few mesh delayed mesh updates after this. Is it a problem?
	//_reception_buffers.mesh_output.clear();

	for (const Vector3i bpos : _blocks_pending_update) {
		VoxelMeshBlockVT *block = _mesh_map.get_block(bpos);
		if (block != nullptr) {
			block->is_in_update_list = false;
		}
	}

	_blocks_pending_update.clear();
	_pending_collisions.clear();
	_mesh_map.for_each_block([this](VoxelMeshBlockVT &block) {
		block.mesh_revision = ++_next_mesh_revision;
		block.pending_mesh_revision = 0;
		block.visual_current = false;
		block.collision_payload_current = false;
		block.collision_ready = false;
	});
}

void VoxelTerrain::remesh_all_blocks() {
	_mesh_map.for_each_block([this](VoxelMeshBlockVT &block) { //
		invalidate_block_mesh(block, false);
	});
}

// At the moment, this function is for client-side use case in multiplayer scenarios
void VoxelTerrain::generate_block_async(Vector3i block_position) {
	if (_data->has_block(block_position, 0)) {
		// Already exists
		return;
	}
	if (_loading_blocks.find(block_position) != _loading_blocks.end()) {
		// Already loading
		return;
	}

	// if (require_notification) {
	// 	new_loading_block.viewers_to_notify.push_back(viewer_id);
	// }

	LoadingBlock new_loading_block;
	new_loading_block.request_id = ++_next_load_request_id;
	const Box3i block_box(_data->block_to_voxel(block_position), Vector3iUtil::create(_data->get_block_size()));
	for (size_t i = 0; i < _paired_viewers.size(); ++i) {
		const PairedViewer &viewer = _paired_viewers[i];
		if (viewer.state.data_box.intersects(block_box)) {
			new_loading_block.viewers.add();
		}
	}

	if (new_loading_block.viewers.get() == 0) {
		return;
	}

	// Schedule a loading request
	// TODO This could also end up loading from stream
	_loading_blocks.insert({ block_position, new_loading_block });
	_blocks_pending_load.push_back(block_position);
}

void VoxelTerrain::start_streamer() {
	// VoxelEngine::get_singleton().set_volume_stream(_volume_id, _stream);
	// VoxelEngine::get_singleton().set_volume_generator(_volume_id, _generator);
}

void VoxelTerrain::stop_streamer() {
	// Invalidate pending tasks
	StreamingDependency::reset(_streaming_dependency, get_stream(), get_generator());
	// VoxelEngine::get_singleton().set_volume_stream(_volume_id, Ref<VoxelStream>());
	// VoxelEngine::get_singleton().set_volume_generator(_volume_id, Ref<VoxelGenerator>());
	_loading_blocks.clear();
	_blocks_pending_load.clear();
	_quick_reloading_blocks.clear();
	_unloaded_saving_blocks.clear();
}

void VoxelTerrain::clear_mesh_map() {
	_pending_collisions.clear();
#ifdef VOXEL_ENABLE_INSTANCER
	if (_instancer != nullptr) {
		VoxelInstancer &instancer = *_instancer;
		_mesh_map.for_each_block([&instancer, this](VoxelMeshBlockVT &block) { //
			instancer.on_mesh_block_exit(block.position, 0);
			if (_visual_view_budget_enabled && block.visual_loaded) {
				_visual_mesh_block_exits.push_back(block.position);
			}
			if (block.is_loaded) {
				emit_mesh_block_exited(block.position);
			}
		});
	} else
#endif
	{
		_mesh_map.for_each_block([this](VoxelMeshBlockVT &block) { //
			if (_visual_view_budget_enabled && block.visual_loaded) {
				_visual_mesh_block_exits.push_back(block.position);
			}
			if (block.is_loaded) {
				emit_mesh_block_exited(block.position);
			}
		});
	}

	_mesh_map.clear();
	flush_mesh_block_exits();
}

void VoxelTerrain::reset_map() {
	// Discard everything, to reload it all

	_data->for_each_block_position([this](const Vector3i &bpos) { //
		emit_data_block_unloaded(bpos);
	});
	_data->reset_maps();

	clear_mesh_map();

	_loading_blocks.clear();
	_blocks_pending_load.clear();
	_blocks_pending_update.clear();
	_blocks_to_save.clear();

	// No need to care about refcounts, we drop everything anyways. Will pair it back on next process.
	_paired_viewers.clear();

	Ref<VoxelGenerator> generator = get_generator();
	if (generator.is_valid()) {
		generator->clear_cache();
	}
}

void VoxelTerrain::post_edit_voxel(Vector3i pos) {
	post_edit_area(Box3i(pos, Vector3i(1, 1, 1)), true);
}

void VoxelTerrain::try_schedule_mesh_update_from_data(const Box3i &box_in_voxels, bool edited) {
	ZN_PROFILE_SCOPE();
	if (_mesher.is_null()) {
		// No mesher, can't do updates
		return;
	}
	// We pad by 1 because neighbor blocks might be affected visually (for example, baked ambient occlusion)
	const Box3i mesh_box = box_in_voxels.padded(1).downscaled(get_mesh_block_size());
	mesh_box.for_each_cell([this, edited](Vector3i pos) {
		VoxelMeshBlockVT *block = _mesh_map.get_block(pos);
		// There isn't necessarily a mesh block, if the edit happens in a boundary,
		// or if it is done next to a viewer that doesn't need meshes
		if (block != nullptr) {
			invalidate_block_mesh(*block, edited);
		}
	});
}

void VoxelTerrain::post_edit_area(Box3i box_in_voxels, bool update_mesh) {
	_data->mark_area_modified(box_in_voxels, nullptr, false);

	box_in_voxels.clip(_data->get_bounds());

	// TODO Maybe remove this in preference for multiplayer synchronizer virtual functions?
	if (_area_edit_notification_enabled) {
		GDVIRTUAL_CALL(_on_area_edited, box_in_voxels.position, box_in_voxels.size);
	}

	if (_multiplayer_synchronizer != nullptr && _multiplayer_synchronizer->is_server()) {
		// TODO This is not efficient when the user does many individual modifications in a specific area.
		// We would either have to batch modified areas somehow, or expose a transactional API to the user
		// (begin(area), edit in area, end(area))
		_multiplayer_synchronizer->send_area(box_in_voxels);
	}

	if (update_mesh) {
		try_schedule_mesh_update_from_data(box_in_voxels, true);

#ifdef VOXEL_ENABLE_INSTANCER
		if (_instancer != nullptr) {
			_instancer->on_area_edited(box_in_voxels);
		}
#endif
	}
}

void VoxelTerrain::_notification(int p_what) {
	struct SetWorldAction {
		World3D *world;
		SetWorldAction(World3D *w) : world(w) {}
		void operator()(VoxelMeshBlockVT &block) {
			block.set_world(world);
		}
	};

	struct SetParentVisibilityAction {
		bool visible;
		SetParentVisibilityAction(bool v) : visible(v) {}
		void operator()(VoxelMeshBlockVT &block) {
			block.set_parent_visible(visible);
		}
	};

	switch (p_what) {
		case NOTIFICATION_ENTER_TREE:
			set_process(true);
#ifdef TOOLS_ENABLED
#ifdef VOXEL_ENABLE_SMOOTH_MESHING
			// In the editor, auto-configure a default mesher, for convenience.
			// Because Godot has a property hint to automatically instantiate a resource, but if that resource is
			// abstract, it doesn't work... and it cannot be a default value because such practice was deprecated with a
			// warning in Godot 4.
			if (Engine::get_singleton()->is_editor_hint() && !get_mesher().is_valid()) {
				Ref<VoxelMesherTransvoxel> mesher;
				mesher.instantiate();
				set_mesher(mesher);
			}
#endif
#endif
			break;

		case NOTIFICATION_PROCESS:
			// Can't do that in enter tree because Godot is "still setting up children".
			// Can't do that in ready either because Godot says node state is locked.
			// This hack is quite miserable.
			VoxelEngineUpdater::ensure_existence(get_tree());

			process();
			break;

		case NOTIFICATION_EXIT_TREE:
			break;

		case NOTIFICATION_ENTER_WORLD: {
			World3D *world = *get_world_3d();
			_mesh_map.for_each_block(SetWorldAction(world));
#ifdef TOOLS_ENABLED
			if (debug_is_draw_enabled()) {
				_debug_renderer.set_world(is_visible_in_tree() ? world : nullptr);
			}
#endif
		} break;

		case NOTIFICATION_EXIT_WORLD:
			_mesh_map.for_each_block(SetWorldAction(nullptr));
#ifdef TOOLS_ENABLED
			_debug_renderer.set_world(nullptr);
#endif
			break;

		case NOTIFICATION_VISIBILITY_CHANGED:
			_mesh_map.for_each_block(SetParentVisibilityAction(is_visible()));
#ifdef TOOLS_ENABLED
			if (debug_is_draw_enabled()) {
				_debug_renderer.set_world(is_visible_in_tree() ? *get_world_3d() : nullptr);
			}
#endif
			break;

		case NOTIFICATION_TRANSFORM_CHANGED: {
			const Transform3D transform = get_global_transform();
			// VoxelEngine::get_singleton().set_volume_transform(_volume_id, transform);

			if (!is_inside_tree()) {
				// The transform and other properties can be set by the scene loader,
				// before we enter the tree
				return;
			}

			_mesh_map.for_each_block([&transform](VoxelMeshBlockVT &block) { //
				block.set_parent_transform(transform);
			});

		} break;

		default:
			break;
	}
}

namespace {

Vector3i get_block_center(Vector3i pos, int bs) {
	return pos * bs + Vector3iUtil::create(bs / 2);
}

void init_sparse_grid_priority_dependency(
		PriorityDependency &dep,
		Vector3i block_position,
		int block_size,
		std::shared_ptr<PriorityDependency::ViewersData> &shared_viewers_data,
		const Transform3D &volume_transform
) {
	const Vector3i voxel_pos = get_block_center(block_position, block_size);
	const float block_radius = block_size / 2;
	dep.shared = shared_viewers_data;
	dep.world_position = to_vec3f(volume_transform.xform(voxel_pos));
	const float transformed_block_radius =
			volume_transform.basis.xform(Vector3(block_radius, block_radius, block_radius)).length();

	// Distance beyond which no field of view can overlap the block.
	// Doubling block radius to account for an extra margin of blocks,
	// since they are used to provide neighbors when meshing
	dep.drop_distance_squared =
			math::squared(shared_viewers_data->highest_view_distance + 2.f * transformed_block_radius);
}

void request_block_load(
		VolumeID volume_id,
		std::shared_ptr<StreamingDependency> stream_dependency,
		Vector3i block_pos,
		std::shared_ptr<PriorityDependency::ViewersData> &shared_viewers_data,
		const Transform3D volume_transform,
		BufferedTaskScheduler &scheduler,
		bool use_gpu,
		const std::shared_ptr<VoxelData> &voxel_data
) {
	ZN_ASSERT(stream_dependency != nullptr);

#ifdef VOXEL_ENABLE_GPU
	if (use_gpu && (stream_dependency->generator.is_null() || !stream_dependency->generator->supports_shaders())) {
		use_gpu = false;
	}
#endif

	const unsigned int data_block_size = voxel_data->get_block_size();

	if (stream_dependency->stream.is_valid()) {
		PriorityDependency priority_dependency;
		init_sparse_grid_priority_dependency(
				priority_dependency, block_pos, data_block_size, shared_viewers_data, volume_transform
		);

		const bool request_instances = false;
		LoadBlockDataTask *task = ZN_NEW(LoadBlockDataTask(
				volume_id,
				block_pos,
				0,
				data_block_size,
				request_instances,
				stream_dependency,
				priority_dependency,
				true,
				use_gpu,
				voxel_data,
				TaskCancellationToken()
		));

		scheduler.push_io_task(task);

	} else {
		// Directly generate the block without checking the stream
		ERR_FAIL_COND(stream_dependency->generator.is_null());

		VoxelGenerator::BlockTaskParams params;
		params.format = voxel_data->get_format();
		params.volume_id = volume_id;
		params.block_position = block_pos;
		params.block_size = data_block_size;
		params.stream_dependency = stream_dependency;
#ifdef VOXEL_ENABLE_GPU
		params.use_gpu = use_gpu;
#endif
		params.data = voxel_data;

		init_sparse_grid_priority_dependency(
				params.priority_dependency, block_pos, data_block_size, shared_viewers_data, volume_transform
		);

		IThreadedTask *task = stream_dependency->generator->create_block_task(params);

		scheduler.push_main_task(task);
	}
}

} // namespace

void VoxelTerrain::send_data_load_requests() {
	ZN_PROFILE_SCOPE();

	if (_blocks_pending_load.size() > 0) {
		std::shared_ptr<PriorityDependency::ViewersData> shared_viewers_data =
				VoxelEngine::get_singleton().get_shared_viewers_data_from_default_world();

		const Transform3D volume_transform = get_global_transform();

		BufferedTaskScheduler &scheduler = BufferedTaskScheduler::get_for_current_thread();

		// Blocks to load
		for (size_t i = 0; i < _blocks_pending_load.size(); ++i) {
			const Vector3i block_pos = _blocks_pending_load[i];

			auto saving_block_it = _unloaded_saving_blocks.find(block_pos);
			const bool quick_reloading = saving_block_it != _unloaded_saving_blocks.end();

			if (quick_reloading) {
				ZN_PROFILE_SCOPE_NAMED("Quick reloading");
				// The block is unloaded and currently waiting to be saved but we already want it back. This simulates a
				// request and will complete on the next process.
				// Ideally this shouldn't happen often. This is a corner case that occurs if the player moves fast
				// back and forth or the task runner is overloaded.
				std::shared_ptr<VoxelBuffer> voxel_data =
						make_shared_instance<VoxelBuffer>(VoxelBuffer::ALLOCATOR_POOL);
				// Duplicating to make sure the saving version doesn't get altered by possible upcoming modifications.
				saving_block_it->second->copy_to(*voxel_data, true);
				_quick_reloading_blocks.push_back(QuickReloadingBlock{ voxel_data, block_pos });
				// Don't erase it just yet, we may only do this once we know it is saved
				// _unloaded_saving_blocks.erase(saving_block_it);

				// Notes:
				// Could we change the design so that saving tasks actually save a box of VoxelData?
				// To do that we would have to NOT remove data blocks of which refcount becomes 0. Instead, ownership
				// would sort of be given to a saving task. That task would make a copy of modified chunks and only then
				// remove them if they still have 0 viewers.
				// If a viewer moves back into the area, it would simply find the chunks again and no loading would be
				// needed. If those chunks get modified while saving is underway, it would still work fine as the saving
				// task would lock the saved regions for reading (which is currently a problem already, because no
				// locking actually occurs!).

			} else {
				request_block_load(
						_volume_id,
						_streaming_dependency,
						block_pos,
						shared_viewers_data,
						volume_transform,
						scheduler,
						_generator_use_gpu,
						_data
				);
			}
		}
		scheduler.flush();
		_blocks_pending_load.clear();
	}
}

void VoxelTerrain::consume_block_data_save_requests(
		BufferedTaskScheduler &task_scheduler,
		std::shared_ptr<AsyncDependencyTracker> saving_tracker,
		bool with_flush
) {
	ZN_PROFILE_SCOPE();

	// Blocks to save
	if (get_stream().is_valid()) {
		for (const VoxelData::BlockToSave &b : _blocks_to_save) {
			ZN_PRINT_VERBOSE(format("Requesting save of block {}", b.position));

			SaveBlockDataTask *task = ZN_NEW(SaveBlockDataTask(
					_volume_id, b.position, 0, b.voxels, _streaming_dependency, saving_tracker, with_flush
			));

			// No priority data, saving doesn't need sorting.
			task_scheduler.push_io_task(task);
		}
	} else {
		if (_blocks_to_save.size() > 0) {
			ZN_PRINT_VERBOSE(format("Not saving {} blocks because no stream is assigned", _blocks_to_save.size()));
		}
	}

	// print_line(String("Sending {0} block requests").format(varray(input.blocks_to_emerge.size())));
	_blocks_to_save.clear();
}

void VoxelTerrain::emit_data_block_loaded(Vector3i bpos) {
	// Not sure about exposing buffers directly... some stuff on them is useful to obtain directly,
	// but also it allows scripters to mess with voxels in a way they should not.
	// Example: modifying voxels without locking them first, while another thread may be reading them at the same
	// time. The same thing could happen the other way around (threaded task modifying voxels while you try to read
	// them). It isn't planned to expose VoxelBuffer locks because there are too many of them, it may likely shift
	// to another system in the future, and might even be changed to no longer inherit Reference. So unless this is
	// absolutely necessary, buffers aren't exposed. Workaround: use VoxelTool
	// const Variant vbuffer = block->voxels;
	// const Variant *args[2] = { &vpos, &vbuffer };
	emit_signal(VoxelStringNames::get_singleton().block_loaded, bpos);
}

void VoxelTerrain::emit_data_block_unloaded(Vector3i bpos) {
	emit_signal(VoxelStringNames::get_singleton().block_unloaded, bpos);
}

void VoxelTerrain::emit_mesh_block_entered(Vector3i bpos) {
	// Not sure about exposing buffers directly... some stuff on them is useful to obtain directly,
	// but also it allows scripters to mess with voxels in a way they should not.
	// Example: modifying voxels without locking them first, while another thread may be reading them at the same
	// time. The same thing could happen the other way around (threaded task modifying voxels while you try to read
	// them). It isn't planned to expose VoxelBuffer locks because there are too many of them, it may likely shift
	// to another system in the future, and might even be changed to no longer inherit Reference. So unless this is
	// absolutely necessary, buffers aren't exposed. Workaround: use VoxelTool
	// const Variant vbuffer = block->voxels;
	// const Variant *args[2] = { &vpos, &vbuffer };
	emit_signal(VoxelStringNames::get_singleton().mesh_block_entered, bpos);
}

void VoxelTerrain::emit_mesh_block_exited(Vector3i bpos) {
	static const StringName batch_signal("mesh_blocks_exited");
	const StringName &individual_signal = VoxelStringNames::get_singleton().mesh_block_exited;
	if (has_connections(batch_signal)) {
		_mesh_block_exits.push_back(bpos);
	}
	if (has_connections(individual_signal)) {
		const ProfilingClock clock;
		emit_signal(individual_signal, bpos);
		_stats.time_detect_exit_signal_us += clock.get_elapsed_microseconds();
	}
}

void VoxelTerrain::flush_mesh_block_exits() {
	if (!_visual_mesh_block_exits.empty()) {
		const ProfilingClock clock;
		static const StringName visual_signal("visual_mesh_blocks_exited");
		if (has_connections(visual_signal)) {
			TypedArray<Vector3i> positions;
			positions.resize(_visual_mesh_block_exits.size());
			for (size_t i = 0; i < _visual_mesh_block_exits.size(); ++i) {
				positions[i] = _visual_mesh_block_exits[i];
			}
			_visual_mesh_block_exits.clear();
			emit_signal(visual_signal, positions);
		} else {
			_visual_mesh_block_exits.clear();
		}
		_stats.time_detect_exit_signal_us += clock.get_elapsed_microseconds();
	}
	if (_mesh_block_exits.empty()) {
		return;
	}
	TypedArray<Vector3i> positions;
	positions.resize(_mesh_block_exits.size());
	for (size_t i = 0; i < _mesh_block_exits.size(); ++i) {
		positions[i] = _mesh_block_exits[i];
	}
	_mesh_block_exits.clear();
	const ProfilingClock clock;
	emit_signal(StringName("mesh_blocks_exited"), positions);
	_stats.time_detect_exit_signal_us += clock.get_elapsed_microseconds();
}

bool VoxelTerrain::try_get_paired_viewer_index(ViewerID id, size_t &out_i) const {
	for (size_t i = 0; i < _paired_viewers.size(); ++i) {
		const PairedViewer &p = _paired_viewers[i];
		if (p.id == id) {
			out_i = i;
			return true;
		}
	}
	return false;
}

// TODO It is unclear yet if this API will stay. I have a feeling it might consume a lot of CPU
void VoxelTerrain::notify_data_block_enter(const VoxelDataBlock &block, Vector3i bpos, ViewerID viewer_id) {
	if (!VoxelEngine::get_singleton().viewer_exists(viewer_id)) {
		// The viewer might have been removed between the moment we requested the block and the moment we finished
		// loading it
		return;
	}
	if (_data_block_enter_info_obj == nullptr) {
		_data_block_enter_info_obj = zylann::godot::make_unique<VoxelDataBlockEnterInfo>();
	}
	const int network_peer_id = VoxelEngine::get_singleton().get_viewer_network_peer_id(viewer_id);
	_data_block_enter_info_obj->network_peer_id = network_peer_id;
	_data_block_enter_info_obj->voxel_block = block;
	_data_block_enter_info_obj->block_position = bpos;

	if (!GDVIRTUAL_CALL(_on_data_block_entered, _data_block_enter_info_obj.get()) &&
		_multiplayer_synchronizer == nullptr) {
		WARN_PRINT_ONCE("VoxelTerrain::_on_data_block_entered is unimplemented!");
	}

	if (_multiplayer_synchronizer != nullptr && !Engine::get_singleton()->is_editor_hint() &&
		network_peer_id != MultiplayerPeer::TARGET_PEER_SERVER && _multiplayer_synchronizer->is_server()) {
		_multiplayer_synchronizer->send_block(network_peer_id, block, bpos);
	}
}

void VoxelTerrain::process() {
	ZN_PROFILE_SCOPE();

#ifdef VOXEL_ENABLE_GPU
	if (get_generator_use_gpu()) {
		Ref<VoxelGenerator> generator = get_generator();
		if (generator.is_valid() && generator->supports_shaders() &&
			generator->get_block_rendering_shader() == nullptr) {
			generator->compile_shaders();
		}
	}
#endif

	{
		for (const QuickReloadingBlock &qrb : _quick_reloading_blocks) {
			VoxelEngine::BlockDataOutput ob{
				VoxelEngine::BlockDataOutput::TYPE_LOADED, //
				qrb.voxels, //
#ifdef VOXEL_ENABLE_INSTANCER
				// TODO This doesn't work with VoxelInstancer because it unloads based on meshes...
				nullptr, //
#endif
				qrb.position, //
				0, // lod_index
				false, // dropped
				false, // max_lod_hint
				false, // initial_load
				false, // had_instances
				true // had_voxels
			};
			apply_data_block_response(ob);
		}
		_quick_reloading_blocks.clear();
	}

	process_viewers();
	// process_received_data_blocks();
	process_meshing();

#ifdef TOOLS_ENABLED
	if (debug_is_draw_enabled() && is_visible_in_tree()) {
		process_debug_draw();
	}
#endif
}

void VoxelTerrain::process_viewers() {
	ProfilingClock profiling_clock;
	_stats.time_detect_pair_us = 0;
	_stats.time_detect_data_us = 0;
	_stats.time_detect_mesh_view_us = 0;
	_stats.time_detect_mesh_unview_us = 0;
	_stats.time_detect_drop_mesh_us = 0;
	_stats.time_detect_drop_collision_us = 0;
	_stats.time_detect_exit_signal_us = 0;
	_stats.visual_view_steps = 0;
	_stats.visual_view_pending_steps = 0;

	// Ordered by ascending index in paired viewers list
	StdVector<size_t> unpaired_viewer_indexes;

	// Sync here to make sure tasks evaluate a more up-to-date distance. Otherwise, a viewer could spawn (or teleport
	// far away), trigger tasks, but if sync still hasn't run by the time a task priority gets evaluated, the task could
	// cancel itself because "too far from viewers".
	// Not ideal since VoxelEngine already calls this, but it should be quick enough.
	// An alternative is to use explicit cancellation tokens, which are used in VLT Clipbox.
	VoxelEngine::get_singleton().sync_viewers_task_priority_data();

	// Retain the editor viewer for other scenes. Release this terrain's
	// override even when the owning window was destroyed unexpectedly.
	if (_has_authoring_viewer && !VoxelEngine::get_singleton().viewer_exists(_authoring_viewer_id)) {
		_has_authoring_viewer = false;
	}
	const auto accepts_viewer = [this](ViewerID id) {
		return !_has_authoring_viewer || id == _authoring_viewer_id;
	};

	// Update viewers
	{
		// Our node doesn't have bounds yet, so for now viewers are always paired.
		// TODO Update: the node has bounds now, need to change this

		// Destroyed viewers
		for (size_t i = 0; i < _paired_viewers.size(); ++i) {
			PairedViewer &p = _paired_viewers[i];
			if (!accepts_viewer(p.id) || !VoxelEngine::get_singleton().viewer_exists(p.id)) {
				ZN_PRINT_VERBOSE(format("Detected destroyed viewer {} in VoxelTerrain", p.id));
				// Interpret removal as nullified view distance so the same code handling loading of blocks
				// will be used to unload those viewed by this viewer.
				// We'll actually remove unpaired viewers in a second pass.
				p.state.vertical_view_distance_voxels = 0;
				p.state.horizontal_view_distance_voxels = 0;
				// Also update boxes, they won't be updated since the viewer has been removed.
				// Assign prev state, otherwise in some cases resetting boxes would make them equal to prev state,
				// therefore causing no unload
				p.prev_state = p.state;
				p.state.data_box = Box3i();
				p.state.mesh_box = Box3i();
				p.state.collision_box = Box3i();
			}
		}

		const Transform3D local_to_world_transform = get_global_transform();
		const Transform3D world_to_local_transform = local_to_world_transform.affine_inverse();

		// Note, this does not support non-uniform scaling
		// TODO There is probably a better way to do this
		const float view_distance_scale = world_to_local_transform.basis.xform(Vector3(1, 0, 0)).length();

		const Box3i bounds_in_voxels = _data->get_bounds();

		const Box3i bounds_in_data_blocks = bounds_in_voxels.downscaled(get_data_block_size());
		const Box3i bounds_in_mesh_blocks = bounds_in_voxels.downscaled(get_mesh_block_size());

		struct UpdatePairedViewer {
			VoxelTerrain &self;
			const Box3i bounds_in_data_blocks;
			const Box3i bounds_in_mesh_blocks;
			const Transform3D world_to_local_transform;
			const float view_distance_scale;

			inline void operator()(ViewerID viewer_id, const VoxelEngine::Viewer &viewer) {
				size_t paired_viewer_index;
				if (!self.try_get_paired_viewer_index(viewer_id, paired_viewer_index)) {
					// New viewer
					PairedViewer p;
					p.id = viewer_id;
					const VoxelEngine &engine = VoxelEngine::get_singleton();
					// Fixed-Lod blocky worlds with a scripted generator do not depend on
					// multipass's rectangular reservation or multiplayer block notifications.
					const Ref<VoxelGeneratorScript> script_generator = self.get_generator();
					p.budget_visual = self._visual_view_budget_enabled && self._multiplayer_synchronizer == nullptr &&
							script_generator.is_valid() &&
							viewer.view_distances.horizontal >= 256 && engine.is_viewer_requiring_visuals(viewer_id) &&
							!engine.is_viewer_requiring_collisions(viewer_id);
					paired_viewer_index = self._paired_viewers.size();
					self._paired_viewers.push_back(std::move(p));
					ZN_PRINT_VERBOSE(format("Pairing viewer {} to VoxelTerrain", viewer_id));
				}

				PairedViewer &paired_viewer = self._paired_viewers[paired_viewer_index];
				paired_viewer.prev_state = paired_viewer.state;
				PairedViewer::State &state = paired_viewer.state;

				const unsigned int view_distance_voxels_h = static_cast<unsigned int>(
						static_cast<float>(viewer.view_distances.horizontal) * view_distance_scale
				);
				const unsigned int view_distance_voxels_v = static_cast<unsigned int>(
						static_cast<float>(viewer.view_distances.vertical) * view_distance_scale
				);

				const Vector3 local_position = world_to_local_transform.xform(viewer.world_position);

				const unsigned int limit = self._has_authoring_viewer ? 512u : self._max_view_distance_voxels;
				state.horizontal_view_distance_voxels = math::min(view_distance_voxels_h, limit);
				state.vertical_view_distance_voxels = math::min(view_distance_voxels_v, limit);

				state.local_position_voxels = math::floor_to_int(local_position);
				state.requires_collisions = VoxelEngine::get_singleton().is_viewer_requiring_collisions(viewer_id);
				state.requires_meshes =
						VoxelEngine::get_singleton().is_viewer_requiring_visuals(viewer_id) && self._mesher.is_valid();

				// Update data and mesh view boxes

				const int data_block_size = self.get_data_block_size();
				const int mesh_block_size = self.get_mesh_block_size();

				int view_distance_data_blocks_h;
				int view_distance_data_blocks_v;
				Vector3i data_block_pos;

				if (state.requires_meshes || state.requires_collisions) {
					const int view_distance_mesh_blocks_h =
							math::ceildiv(state.horizontal_view_distance_voxels, mesh_block_size);
					const int view_distance_mesh_blocks_v =
							math::ceildiv(state.vertical_view_distance_voxels, mesh_block_size);
					int collision_blocks_h = view_distance_mesh_blocks_h;
					int collision_blocks_v = view_distance_mesh_blocks_v;
					if (self._collision_view_distance > 0 && state.horizontal_view_distance_voxels > 0) {
						const int collision_h = math::min(state.horizontal_view_distance_voxels, self._collision_view_distance);
						const int64_t view_h = state.horizontal_view_distance_voxels;
						const int64_t scaled_v = int64_t(state.vertical_view_distance_voxels) * collision_h;
						const int collision_v = (scaled_v + view_h - 1) / view_h;
						collision_blocks_h = math::ceildiv(collision_h, mesh_block_size);
						collision_blocks_v = math::ceildiv(collision_v, mesh_block_size);
					}

					const int render_to_data_factor = (mesh_block_size / data_block_size);
					const Vector3i mesh_block_pos = math::floordiv(state.local_position_voxels, mesh_block_size);

					// Adding one block of padding because meshing requires neighbors
					view_distance_data_blocks_h = (state.requires_meshes ? view_distance_mesh_blocks_h : collision_blocks_h) *
							render_to_data_factor + 1;
					view_distance_data_blocks_v = (state.requires_meshes ? view_distance_mesh_blocks_v : collision_blocks_v) *
							render_to_data_factor + 1;

					data_block_pos = mesh_block_pos * render_to_data_factor;
					state.mesh_box = state.requires_meshes ? Box3i::from_center_extents(
											 mesh_block_pos,
											 Vector3i(
													 view_distance_mesh_blocks_h,
													 view_distance_mesh_blocks_v,
													 view_distance_mesh_blocks_h
											 )
					)
											 .clipped(bounds_in_mesh_blocks) : Box3i();
					state.collision_box = state.requires_collisions ?
							Box3i::from_center_extents(mesh_block_pos, Vector3i(collision_blocks_h, collision_blocks_v, collision_blocks_h))
									.clipped(bounds_in_mesh_blocks) : Box3i();

				} else {
					view_distance_data_blocks_h = math::ceildiv(state.horizontal_view_distance_voxels, data_block_size);
					view_distance_data_blocks_v = math::ceildiv(state.vertical_view_distance_voxels, data_block_size);

					data_block_pos = math::floordiv(state.local_position_voxels, data_block_size);
					state.mesh_box = Box3i();
					state.collision_box = Box3i();
				}

				state.data_box = Box3i::from_center_extents(
										 data_block_pos,
										 Vector3i(
												 view_distance_data_blocks_h,
												 view_distance_data_blocks_v,
												 view_distance_data_blocks_h
										 )
				)
										 .clipped(bounds_in_data_blocks);
			}
		};

		// New viewers and updates. Removed viewers won't be iterated but are still paired until later.
		UpdatePairedViewer u{
			*this, bounds_in_data_blocks, bounds_in_mesh_blocks, world_to_local_transform, view_distance_scale
		};
		VoxelEngine::get_singleton().for_each_viewer([&](ViewerID id, const VoxelEngine::Viewer &viewer) {
			if (accepts_viewer(id)) {
				u(id, viewer);
			}
		});
	}

	const bool can_load_blocks =
			((_automatic_loading_enabled &&
			  (_multiplayer_synchronizer == nullptr || _multiplayer_synchronizer->is_server())) &&
			 ((get_stream().is_valid() && get_stream()->is_runnable()) ||
			  (get_generator().is_valid() && get_generator()->is_runnable())));

	_stats.time_detect_pair_us = profiling_clock.get_elapsed_microseconds();

	// Find out which blocks need to appear and which need to be unloaded
	{
		ZN_PROFILE_SCOPE();
		const ProfilingClock visual_clock;
		const Box3i data_bounds = _data->get_bounds().downscaled(get_data_block_size());

		for (size_t i = 0; i < _paired_viewers.size(); ++i) {
			PairedViewer &viewer = _paired_viewers[i];
			const bool viewer_exists = accepts_viewer(viewer.id) && VoxelEngine::get_singleton().viewer_exists(viewer.id);
			if (viewer.budget_visual) {
				if (viewer.state.mesh_box != viewer.prev_state.mesh_box || viewer.state.data_box != viewer.prev_state.data_box) {
					const Ref<VoxelGenerator> generator = get_generator();
					if (generator.is_valid() && viewer.state.data_box != viewer.prev_state.data_box) {
						generator->process_viewer_diff(viewer.id, viewer.state.data_box, viewer.prev_state.data_box);
					}
					plan_visual_view_steps(viewer, data_bounds);
				}
				// Pace the moving fringe of a wide view. A tile can queue 64 meshes,
				// and an individual upload cannot be interrupted by the apply budget.
				// Keep full throughput on initial fill, major jumps and teardown.
				const bool fringe = viewer_exists && viewer.applied_visual_tiles.size() >= 512 &&
						viewer.visual_steps.size() <= 512;
				const uint64_t step_limit = fringe ? 5 : 12;
				const uint64_t time_limit_us = fringe ? 600 : 1200;
				while ((can_load_blocks || !viewer_exists) && viewer.next_visual_step < viewer.visual_steps.size() &&
						_stats.visual_view_steps < step_limit &&
						(_stats.visual_view_steps == 0 || visual_clock.get_elapsed_microseconds() < time_limit_us)) {
					apply_visual_view_step(viewer);
					++_stats.visual_view_steps;
				}
				_stats.visual_view_pending_steps += viewer.visual_steps.size() - viewer.next_visual_step;
				if (!viewer_exists && viewer.applied_visual_tiles.empty()) {
					unpaired_viewer_indexes.push_back(i);
				}
				continue;
			}
			if (!viewer_exists) {
				unpaired_viewer_indexes.push_back(i);
			}

			{
				const Box3i &new_data_box = viewer.state.data_box;
				const Box3i &prev_data_box = viewer.prev_state.data_box;

				if (prev_data_box != new_data_box) {
					const ProfilingClock clock;
					process_viewer_data_box_change(viewer.id, prev_data_box, new_data_box, can_load_blocks);
					_stats.time_detect_data_us += clock.get_elapsed_microseconds();
				}
			}

			const auto update_view = [this](Box3i from, Box3i to, bool visual, bool collision, bool entering) {
				if (from == to) {
					return;
				}
				const ProfilingClock clock;
				from.difference(to, [this, visual, collision, entering](Box3i box) {
					box.for_each_cell([this, visual, collision, entering](Vector3i pos) {
						if (entering) {
							view_mesh_block(pos, visual, collision);
						} else {
							unview_mesh_block(pos, visual, collision);
						}
					});
				});
				(entering ? _stats.time_detect_mesh_view_us : _stats.time_detect_mesh_unview_us) +=
						clock.get_elapsed_microseconds();
			};
			const PairedViewer::State &next = viewer.state;
			const PairedViewer::State &prev = viewer.prev_state;
			// Combined viewers keep the original one-pass fast path when both bounds match.
			if (next.mesh_box == next.collision_box && prev.mesh_box == prev.collision_box) {
				update_view(next.mesh_box, prev.mesh_box, true, true, true);
				update_view(prev.mesh_box, next.mesh_box, true, true, false);
			} else {
				// Acquire new demand before dropping old demand when a block changes roles.
				update_view(next.mesh_box, prev.mesh_box, true, false, true);
				update_view(next.collision_box, prev.collision_box, false, true, true);
				update_view(prev.mesh_box, next.mesh_box, true, false, false);
				update_view(prev.collision_box, next.collision_box, false, true, false);
			}
		}
	}

	flush_mesh_block_exits();
	_stats.time_detect_required_blocks = profiling_clock.restart();

	// We no longer need unpaired viewers.
	for (size_t i = 0; i < unpaired_viewer_indexes.size(); ++i) {
		// Iterating backward so indexes of paired viewers that need removal will not change because of the removal
		// itself
		const size_t vi = unpaired_viewer_indexes[unpaired_viewer_indexes.size() - i - 1];
		ZN_PRINT_VERBOSE(format("Unpairing viewer {} from VoxelTerrain", _paired_viewers[vi].id));
		if (vi != _paired_viewers.size() - 1) {
			_paired_viewers[vi] = std::move(_paired_viewers.back());
		}
		_paired_viewers.pop_back();
	}

	// It's possible the user didn't set a stream yet, or it is turned off
	if (can_load_blocks) {
		send_data_load_requests();
		BufferedTaskScheduler &task_scheduler = BufferedTaskScheduler::get_for_current_thread();
		consume_block_data_save_requests(task_scheduler, nullptr, false);
		task_scheduler.flush();
	}

	_stats.time_request_blocks_to_load = profiling_clock.restart();
}

void VoxelTerrain::plan_visual_view_steps(PairedViewer &viewer, Box3i data_bounds) {
	// Each tile commits independently. Replanning against the applied tiles drops
	// unsent work when the player reverses direction, without touching applied references.
	constexpr int tile_size = 4;
	const Box3i desired = viewer.state.mesh_box;
	const int factor = get_mesh_block_size() / get_data_block_size();
	viewer.visual_steps.clear();
	viewer.next_visual_step = 0;
	if (!desired.is_empty()) {
		desired.downscaled(tile_size).for_each_cell([&](Vector3i key) {
			const Box3i mesh = Box3i(key * tile_size, Vector3iUtil::create(tile_size)).clipped(desired);
			const Box3i data = mesh.scaled(factor).padded(1).clipped(data_bounds);
			const auto old = viewer.applied_visual_tiles.find(key);
			if (old == viewer.applied_visual_tiles.end() || old->second.mesh_box != mesh || old->second.data_box != data) {
				viewer.visual_steps.push_back({ key, { mesh, data } });
			}
		});
	}
	for (const auto &old : viewer.applied_visual_tiles) {
		if (desired.is_empty() || !Box3i(old.first * tile_size, Vector3iUtil::create(tile_size)).intersects(desired)) {
			viewer.visual_steps.push_back({ old.first, {} });
		}
	}
	const Vector3i center = math::floordiv(viewer.state.local_position_voxels, get_mesh_block_size() * tile_size);
	std::sort(viewer.visual_steps.begin(), viewer.visual_steps.end(), [center](const auto &a, const auto &b) {
		// Retire tiles that no longer intersect the target before acquiring whole
		// new tiles. This bounds residency when a viewer repeatedly teleports.
		if (a.tile.mesh_box.is_empty() != b.tile.mesh_box.is_empty()) {
			return a.tile.mesh_box.is_empty();
		}
		return to_vec3(a.key - center).length_squared() < to_vec3(b.key - center).length_squared();
	});
}

void VoxelTerrain::apply_visual_view_step(PairedViewer &viewer) {
	const PairedViewer::VisualStep &step = viewer.visual_steps[viewer.next_visual_step++];
	const auto it = viewer.applied_visual_tiles.find(step.key);
	const PairedViewer::VisualTile old = it == viewer.applied_visual_tiles.end() ? PairedViewer::VisualTile{} : it->second;
	const PairedViewer::VisualTile &next = step.tile;
	const auto each_difference = [](Box3i from, Box3i to, auto action) {
		if (!from.is_empty() && from != to) {
			from.difference(to, action);
		}
	};
	const ProfilingClock add_data_clock;
	each_difference(next.data_box, old.data_box, [&](Box3i box) {
		process_viewer_data_box_change(viewer.id, Box3i(), box, true, false);
	});
	_stats.time_detect_data_us += add_data_clock.get_elapsed_microseconds();
	const ProfilingClock enter_clock;
	each_difference(next.mesh_box, old.mesh_box, [this](Box3i box) {
		box.for_each_cell([this](Vector3i pos) { view_mesh_block(pos, true, false); });
	});
	_stats.time_detect_mesh_view_us += enter_clock.get_elapsed_microseconds();
	const ProfilingClock exit_clock;
	each_difference(old.mesh_box, next.mesh_box, [this](Box3i box) {
		box.for_each_cell([this](Vector3i pos) { unview_mesh_block(pos, true, false); });
	});
	_stats.time_detect_mesh_unview_us += exit_clock.get_elapsed_microseconds();
	const ProfilingClock remove_data_clock;
	each_difference(old.data_box, next.data_box, [&](Box3i box) {
		process_viewer_data_box_change(viewer.id, box, Box3i(), false, false);
	});
	_stats.time_detect_data_us += remove_data_clock.get_elapsed_microseconds();
	if (next.mesh_box.is_empty()) {
		viewer.applied_visual_tiles.erase(step.key);
	} else {
		viewer.applied_visual_tiles[step.key] = next;
	}
}

void VoxelTerrain::process_viewer_data_box_change(
		const ViewerID viewer_id,
		const Box3i prev_data_box,
		const Box3i new_data_box,
		const bool can_load_blocks,
		const bool notify_generator
) {
	ZN_PROFILE_SCOPE();
	ZN_ASSERT_RETURN(prev_data_box != new_data_box);

	static thread_local StdVector<Vector3i> tls_missing_blocks;
	static thread_local StdVector<Vector3i> tls_found_blocks_positions;

	Ref<VoxelGenerator> generator = get_generator();
	if (notify_generator && generator.is_valid()) {
		generator->process_viewer_diff(viewer_id, new_data_box, prev_data_box);
	}

	// Unview blocks that just fell out of range
	//
	// TODO Any reason to unview old blocks before viewing new blocks?
	// Because if a viewer is removed and another is added, it will reload the whole area even if their box is the same.
	{
		const bool may_save = get_stream().is_valid() && get_stream()->is_runnable();

		tls_missing_blocks.clear();
		tls_found_blocks_positions.clear();

		const unsigned int to_save_index0 = _blocks_to_save.size();

		// Decrement refcounts from loaded blocks, and unload them
		prev_data_box.difference(new_data_box, [this, may_save](Box3i out_of_range_box) {
			// ZN_PRINT_VERBOSE(format("Unview data box {}", out_of_range_box));
			_data->unview_area(
					out_of_range_box,
					0,
					&tls_found_blocks_positions,
					&tls_missing_blocks,
					may_save ? &_blocks_to_save : nullptr
			);
		});

		// Temporarily store unloaded blocks in a map until saving completes
		for (unsigned int i = to_save_index0; i < _blocks_to_save.size(); ++i) {
			const VoxelData::BlockToSave &bts = _blocks_to_save[i];
			_unloaded_saving_blocks[bts.position] = bts.voxels;
		}

		{
			ZN_PROFILE_SCOPE_NAMED("Unload signals");
			// Remove loading blocks (those were loaded and had their refcount reach zero)
			for (const Vector3i bpos : tls_found_blocks_positions) {
				emit_data_block_unloaded(bpos);
				// TODO If they were loaded, why would they be in loading blocks?
				// Probably in case we move so fast that blocks haven't even finished loading
				_loading_blocks.erase(bpos);
			}
		}

		// Remove refcount from loading blocks, and cancel loading if it reaches zero
		{
			ZN_PROFILE_SCOPE_NAMED("Cancel missing blocks");
			for (const Vector3i bpos : tls_missing_blocks) {
				auto loading_block_it = _loading_blocks.find(bpos);
				if (loading_block_it == _loading_blocks.end()) {
					ZN_PRINT_VERBOSE("Request to unview a loading block that was never requested");
					// Not expected, but fine I guess
					continue;
				}

				LoadingBlock &loading_block = loading_block_it->second;
				loading_block.viewers.remove();

				if (loading_block.viewers.get() == 0) {
					// No longer want to load it
					_loading_blocks.erase(loading_block_it);

					// TODO Do we really need that vector after all?
					for (size_t i = 0; i < _blocks_pending_load.size(); ++i) {
						if (_blocks_pending_load[i] == bpos) {
							_blocks_pending_load[i] = _blocks_pending_load.back();
							_blocks_pending_load.pop_back();
							break;
						}
					}
				}
			}
		}
	}

	// View blocks coming into range
	if (can_load_blocks) {
		const bool require_notifications =
				(_block_enter_notification_enabled ||
				 (_multiplayer_synchronizer != nullptr && _multiplayer_synchronizer->is_server())) &&
				VoxelEngine::get_singleton().viewer_exists(viewer_id) && // Could be a destroyed viewer
				VoxelEngine::get_singleton().is_viewer_requiring_data_block_notifications(viewer_id);

		static thread_local StdVector<VoxelDataBlock> tls_found_blocks;

		tls_missing_blocks.clear();
		tls_found_blocks.clear();
		tls_found_blocks_positions.clear();

		new_data_box.difference(prev_data_box, [this](Box3i box_to_load) {
			// ZN_PRINT_VERBOSE(format("View data box {}", box_to_load));
			_data->view_area(box_to_load, 0, &tls_missing_blocks, &tls_found_blocks_positions, &tls_found_blocks);
		});

		// Schedule loading of missing blocks
		{
			ZN_PROFILE_SCOPE_NAMED("Gather missing blocks");
			for (const Vector3i missing_bpos : tls_missing_blocks) {
				auto loading_block_it = _loading_blocks.find(missing_bpos);

				if (loading_block_it == _loading_blocks.end()) {
					// First viewer to request it
					LoadingBlock new_loading_block;
					new_loading_block.request_id = ++_next_load_request_id;
					new_loading_block.viewers.add();

					if (require_notifications) {
						new_loading_block.viewers_to_notify.push_back(viewer_id);
					}

					_loading_blocks.insert({ missing_bpos, new_loading_block });
					_blocks_pending_load.push_back(missing_bpos);

				} else {
					// More viewers
					LoadingBlock &loading_block = loading_block_it->second;
					loading_block.viewers.add();

					if (require_notifications) {
						loading_block.viewers_to_notify.push_back(viewer_id);
					}
				}
			}
		}

		if (require_notifications) {
			ZN_PROFILE_SCOPE_NAMED("Enter notifications");
			// Notifications for blocks that were already loaded
			for (unsigned int i = 0; i < tls_found_blocks.size(); ++i) {
				const Vector3i bpos = tls_found_blocks_positions[i];
				const VoxelDataBlock &block = tls_found_blocks[i];
				notify_data_block_enter(block, bpos, viewer_id);
			}
		}

		// Make sure to clear this because it holds refcounted stuff. If we don't, it could crash on exit because the
		// voxel engine deinitializes its stuff before thread_locals get destroyed
		tls_found_blocks.clear();

		// TODO viewers with varying flags during the game is not supported at the moment.
		// They have to be re-created, which may cause world re-load...
	}
}

void VoxelTerrain::apply_data_block_response_timed(VoxelEngine::BlockDataOutput &ob) {
	const ProfilingClock clock;
	apply_data_block_response(ob);
	const uint64_t elapsed = clock.get_elapsed_microseconds();
	_stats.time_apply_data_total_us += elapsed;
	_stats.data_apply_max_result_us = math::max(_stats.data_apply_max_result_us, elapsed);
}

void VoxelTerrain::apply_data_block_response(VoxelEngine::BlockDataOutput &ob) {
	ZN_PROFILE_SCOPE();

	// print_line(String("Receiving {0} blocks").format(varray(output.emerged_blocks.size())));

	if (ob.type == VoxelEngine::BlockDataOutput::TYPE_SAVED) {
		if (ob.dropped) {
			ERR_PRINT(String("Could not save block {0}").format(varray(ob.position)));

		} else if (ob.had_voxels) {
			// TODO What if the version that was saved is older than the one we cached here?
			// For that to be a problem, you'd have to edit a chunk, move away, move back in, edit it again, move away,
			// and have the first save complete before the second.
			// But we may consider adding version numbers, which requires adding block metadata
			_unloaded_saving_blocks.erase(ob.position);

		}
#ifdef VOXEL_ENABLE_INSTANCER
		else if (ob.had_instances && _instancer != nullptr) {
			_instancer->on_data_block_saved(ob.position, ob.lod_index);
		}
#endif
		return;
	}

	CRASH_COND(
			ob.type != VoxelEngine::BlockDataOutput::TYPE_LOADED &&
			ob.type != VoxelEngine::BlockDataOutput::TYPE_GENERATED
	);

	const Vector3i block_pos = ob.position;

	if (ob.dropped) {
		if (_loading_blocks.find(block_pos) == _loading_blocks.end()) {
			// We are no longer expecting this block, ignore
			return;
		}
		// That block was cancelled, but we are still expecting it.
		// We'll have to request it again.
		ZN_PRINT_VERBOSE(
				format("Received a block loading drop while we were still expecting it: "
					   "lod{} ({}, {}, {}), re-requesting it",
					   int(ob.lod_index),
					   ob.position.x,
					   ob.position.y,
					   ob.position.z)
		);

		++_stats.dropped_block_loads;

		_blocks_pending_load.push_back(ob.position);
		return;
	}

	LoadingBlock loading_block;
	{
		auto loading_block_it = _loading_blocks.find(block_pos);

		if (loading_block_it == _loading_blocks.end()) {
			// That block was not requested or is no longer needed, drop it.
			++_stats.dropped_block_loads;
			return;
		}

		// Using move semantics because it can contain an allocated vector
		loading_block = std::move(loading_block_it->second);

		// Now we got the block. If we still have to drop it, the cause will be an error.
		_loading_blocks.erase(loading_block_it);
	}

	ZN_ASSERT_RETURN(ob.voxels != nullptr);

	VoxelDataBlock block(ob.voxels, ob.lod_index);
	block.set_edited(ob.type == VoxelEngine::BlockDataOutput::TYPE_LOADED);
	// Viewers will be set only if the block doesn't already exist
	block.viewers = loading_block.viewers;

	if (block.has_voxels() && block.get_voxels_const().get_size() != Vector3iUtil::create(_data->get_block_size())) {
		// Voxel block size is incorrect, drop it
		ZN_PRINT_ERROR(
				format("Block is different from expected size. Expected {}, got {}",
					   Vector3iUtil::create(_data->get_block_size()),
					   block.get_voxels_const().get_size())
		);
		++_stats.dropped_block_loads;
		return;
	}

	_data->try_set_block(
			block_pos,
			block,
			[
#ifdef DEBUG_ENABLED
					block_pos
#endif
	](VoxelDataBlock &existing_block, const VoxelDataBlock &incoming_block) {
#ifdef DEBUG_ENABLED
				ZN_PRINT_VERBOSE(format("Replacing existing data block {}", block_pos));
#endif
				existing_block.set_voxels(incoming_block.get_voxels_shared());
				existing_block.set_edited(incoming_block.is_edited());
			}
	);

	emit_data_block_loaded(block_pos);

	for (unsigned int i = 0; i < loading_block.viewers_to_notify.size(); ++i) {
		const ViewerID viewer_id = loading_block.viewers_to_notify[i];
		notify_data_block_enter(block, block_pos, viewer_id);
	}

	// The block itself might not be suitable for meshing yet, but blocks surrounding it might be now
	// TODO Optimize: initial loading can hang for a while here.
	// Because lots of blocks are loaded at once, which leads to many block queries.
	try_schedule_mesh_update_from_data(
			Box3i(_data->block_to_voxel(block_pos), Vector3iUtil::create(get_data_block_size()))
	);

	// We might have requested some blocks again (if we got a dropped one while we still need them)
	// if (stream_enabled) {
	// 	send_block_data_requests();
	// }

	// if (_instancer != nullptr && ob.instances != nullptr) {
	// 	_instancer->on_data_block_loaded(ob.position, ob.lod_index, std::move(ob.instances));
	// }
}

// Sets voxel data of a block, discarding existing data if any.
// If the given block coordinates are not inside any viewer's area, this function won't do anything and return
// false. If a block is already loading or generating at this position, it will be cancelled.
bool VoxelTerrain::try_set_block_data(Vector3i position, std::shared_ptr<VoxelBuffer> &voxel_data) {
	ZN_PROFILE_SCOPE();
	ERR_FAIL_COND_V(voxel_data == nullptr, false);

	const Vector3i expected_block_size = Vector3iUtil::create(_data->get_block_size());
	ERR_FAIL_COND_V_MSG(
			voxel_data->get_size() != expected_block_size,
			false,
			String("Block size is different from expected size. "
				   "Expected {0}, got {1}")
					.format(varray(expected_block_size, voxel_data->get_size()))
	);

	// Setup viewers count intersecting with this block
	RefCount refcount;
	for (unsigned int i = 0; i < _paired_viewers.size(); ++i) {
		const PairedViewer &viewer = _paired_viewers[i];
		if (viewer.state.data_box.contains(position)) {
			refcount.add();
		}
	}

	if (refcount.get() == 0) {
		// Actually, this block is not even in range. So we may ignore it.
		// If we don't want this behavior, we could introduce a fake viewer that adds a reference to all blocks in
		// this volume as long as it is enabled?
		ZN_PRINT_VERBOSE("Trying to set a data block outside of any viewer range");
		return false;
	}

	// Cancel loading version if any
	_loading_blocks.erase(position);

	VoxelDataBlock block(voxel_data, 0);
	// TODO How to set the `edited` flag? Does it matter in use cases for this function?
	block.set_edited(true);
	block.viewers = refcount;

	// Create or update block data
	_data->try_set_block(position, block, [](VoxelDataBlock &existing_block, const VoxelDataBlock &incoming_block) {
		existing_block.set_voxels(incoming_block.get_voxels_shared());
		existing_block.set_edited(incoming_block.is_edited());
	});

	// The block itself might not be suitable for meshing yet, but blocks surrounding it might be now
	try_schedule_mesh_update_from_data(
			Box3i(_data->block_to_voxel(position), Vector3iUtil::create(get_data_block_size()))
	);

	return true;
}

bool VoxelTerrain::has_data_block(Vector3i position) const {
	return _data->has_block(position, 0);
}

void VoxelTerrain::process_meshing() {
	ZN_PROFILE_SCOPE();
	ProfilingClock profiling_clock;

	_stats.dropped_block_meshs = 0;

	// Send mesh updates

	const Transform3D volume_transform = get_global_transform();
	std::shared_ptr<PriorityDependency::ViewersData> shared_viewers_data =
			VoxelEngine::get_singleton().get_shared_viewers_data_from_default_world();

	// const int used_channels_mask = get_used_channels_mask();
	const int mesh_to_data_factor = get_mesh_block_size() / get_data_block_size();

	BufferedTaskScheduler &scheduler = BufferedTaskScheduler::get_for_current_thread();

	for (size_t bi = 0; bi < _blocks_pending_update.size(); ++bi) {
		ZN_PROFILE_SCOPE_NAMED("Block");
		const Vector3i mesh_block_pos = _blocks_pending_update[bi];

		VoxelMeshBlockVT *mesh_block = _mesh_map.get_block(mesh_block_pos);

		// If we got here, it must have been because of scheduling an update
		ZN_ASSERT_CONTINUE(mesh_block != nullptr);
		ZN_ASSERT_CONTINUE(mesh_block->is_in_update_list);

		// Pad by 1 because meshing requires neighbors
		const Box3i data_box =
				Box3i(mesh_block_pos * mesh_to_data_factor, Vector3iUtil::create(mesh_to_data_factor)).padded(1);

#ifdef DEBUG_ENABLED
		// We must have picked up a valid data block
		{
			const Vector3i anchor_pos = data_box.position + Vector3i(1, 1, 1);
			ZN_ASSERT_CONTINUE(_data->has_block(anchor_pos, 0));
		}
#endif

		// print_line(String("DDD request {0}").format(varray(mesh_request.render_block_position.to_vec3())));
		// We'll allocate this quite often. If it becomes a problem, it should be easy to pool.
		MeshBlockTask *task = ZN_NEW(MeshBlockTask);
		task->volume_id = _volume_id;
		task->mesh_block_position = mesh_block_pos;
		task->lod_index = 0;
		task->meshing_dependency = _meshing_dependency;
		task->require_visual = mesh_block->mesh_viewers.get() > 0 && !mesh_block->visual_current;
		task->collision_hint = _generate_collisions && mesh_block->collision_viewers.get() > 0 &&
				!mesh_block->collision_payload_current;
		if (!task->require_visual && !task->collision_hint) {
			mesh_block->is_in_update_list = false;
			ZN_DELETE(task);
			continue;
		}
		task->fixed_terrain_revision = mesh_block->mesh_revision;
		if (!task->require_visual && task->collision_hint) {
			++_stats.collision_only_mesh_tasks_total;
		}
		task->data = _data;

		// This iteration order is specifically chosen to match VoxelEngine and threaded access
		_data->get_blocks_with_voxel_data(data_box, 0, to_span(task->blocks));
		task->blocks_count = Vector3iUtil::get_volume_u64(data_box.size);

#ifdef DEBUG_ENABLED
		{
			unsigned int count = 0;
			for (unsigned int i = 0; i < task->blocks_count; ++i) {
				if (task->blocks[i] != nullptr) {
					++count;
				}
			}
			// Blocks that were in the list must have been scheduled because we have data for them!
			if (count == 0) {
				ZN_PRINT_ERROR("Unexpected empty block list in meshing block task");
				ZN_DELETE(task);
				continue;
			}
		}
#endif

		init_sparse_grid_priority_dependency(
				task->priority_dependency,
				task->mesh_block_position,
				get_mesh_block_size(),
				shared_viewers_data,
				volume_transform
		);

		mesh_block->pending_mesh_revision = task->fixed_terrain_revision;
		scheduler.push_main_task(task);

		mesh_block->is_in_update_list = false;
	}

	scheduler.flush();

	_blocks_pending_update.clear();

	_stats.time_request_blocks_to_update = profiling_clock.restart();

	// print_line(String("d:") + String::num(_dirty_blocks.size()) + String(", q:") +
	// String::num(_block_update_queue.size()));
}

void VoxelTerrain::apply_mesh_update(VoxelEngine::BlockMeshOutput &ob) {
	ZN_PROFILE_SCOPE();
	VoxelMeshBlockVT *block = _mesh_map.get_block(ob.position);
	if (block == nullptr || block->pending_mesh_revision != ob.fixed_terrain_revision) {
		++_stats.dropped_block_meshs;
		return;
	}
	block->pending_mesh_revision = 0;
	if (ob.type == VoxelEngine::BlockMeshOutput::TYPE_DROPPED || block->mesh_revision != ob.fixed_terrain_revision) {
		++_stats.dropped_block_meshs;
		try_schedule_mesh_update(*block);
		return;
	}
	if (_mesher.is_null()) {
		return;
	}

	const bool wants_visual = block->mesh_viewers.get() > 0;
	if (wants_visual && ob.visual_was_required) {
		apply_visual_update(*block, ob);
		block->visual_current = true;
	}
	if (_generate_collisions && block->collision_viewers.get() > 0 && ob.collision_was_required) {
		block->collision_payload_current = true;
		if (_collision_submission_budget_enabled) {
			PendingCollision &pending = _pending_collisions[ob.position];
			pending.revision = block->mesh_revision;
			pending.queued_us = Time::get_singleton()->get_ticks_usec();
			if (_mesher->is_generating_collision_surface() && ob.surfaces.collision_surface.submesh_vertex_end == -1) {
				// Blocky colliders own their geometry. Keep rendering arrays out of the collision queue.
				pending.surfaces.collision_surface = std::move(ob.surfaces.collision_surface);
			} else {
				pending.surfaces = std::move(ob.surfaces);
			}
		} else {
			apply_collision(*block, ob.surfaces);
		}
	}
	block->set_visible(wants_visual);
	block->set_parent_visible(is_visible());
	block->set_parent_transform(get_global_transform());
	try_schedule_mesh_update(*block);

	if (wants_visual && ob.visual_was_required && !block->visual_loaded) {
		block->visual_loaded = true;
		if (_visual_view_budget_enabled) {
			const ProfilingClock clock;
			emit_signal(StringName("visual_mesh_block_entered"), ob.position);
			_stats.time_apply_enter_signal_total_us += clock.get_elapsed_microseconds();
		}
	}

	if (!block->is_loaded && (block->visual_current || !wants_visual)) {
		block->is_loaded = true;
		const ProfilingClock clock;
		emit_mesh_block_entered(ob.position);
		_stats.time_apply_enter_signal_total_us += clock.get_elapsed_microseconds();
	}
}

void VoxelTerrain::apply_visual_update(VoxelMeshBlockVT &block, VoxelEngine::BlockMeshOutput &ob) {
	ProfilingClock component_clock;
	Ref<ArrayMesh> mesh;
	Ref<Mesh> shadow_occluder_mesh;
	StdVector<uint16_t> material_indices;
	if (ob.has_mesh_resource) {
		// The mesh was already built as part of the threaded task
		mesh = ob.mesh;
		shadow_occluder_mesh = ob.shadow_occluder_mesh;
		// It can be empty
		material_indices = std::move(ob.mesh_material_indices);
	} else {
		// Can't build meshes in threads, do it here
		material_indices.clear();
		mesh = build_mesh(
				to_span_const(ob.surfaces.surfaces),
				ob.surfaces.primitive_type,
				ob.surfaces.mesh_flags,
				material_indices
		);
		shadow_occluder_mesh = build_mesh(ob.surfaces.shadow_occluder);
	}
	const uint64_t prepared_us = component_clock.get_elapsed_microseconds();
	_stats.time_visual_prepare_total_us += prepared_us;
	if (mesh.is_valid()) {
		if (ob.has_mesh_resource) {
			++_stats.visual_threaded_total;
		} else {
			++_stats.visual_fallback_total;
		}
		const unsigned int surface_count = mesh->get_surface_count();
		for (unsigned int surface_index = 0; surface_index < surface_count; ++surface_index) {
			const unsigned int material_index = material_indices[surface_index];
			Ref<Material> material = _mesher->get_material_by_index(material_index);
			mesh->surface_set_material(surface_index, material);
		}
	}

	const uint64_t material_us = component_clock.get_elapsed_microseconds();
	_stats.time_visual_material_total_us += material_us - prepared_us;
	if (mesh.is_null() && block.has_mesh()) {
		// No surface anymore in this block
#ifdef VOXEL_ENABLE_INSTANCER
		if (_instancer != nullptr) {
			_instancer->on_mesh_block_exit(ob.position, ob.lod);
		}
#endif
	}
	if (ob.surfaces.surfaces.size() > 0 && mesh.is_valid() && !block.has_mesh()) {
		// TODO The mesh could come from an edited region!
		// We would have to know if specific voxels got edited, or different from the generator
		// TODO Support multi-surfaces in VoxelInstancer
#ifdef VOXEL_ENABLE_INSTANCER
		if (_instancer != nullptr) {
			_instancer->on_mesh_block_enter(
					ob.position,
					ob.lod,
					ob.surfaces.surfaces[0].arrays,
					ob.surfaces.collision_surface.submesh_vertex_end,
					ob.surfaces.collision_surface.submesh_index_end
			);
		}
#endif
	}

#ifdef TOOLS_ENABLED
	const RenderingServerEnums::ShadowCastingSetting shadow_occluder_mode = _debug_draw_shadow_occluders
			? RenderingServerEnums::SHADOW_CASTING_SETTING_ON
			: RenderingServerEnums::SHADOW_CASTING_SETTING_SHADOWS_ONLY;
#endif

	block.set_mesh(
			mesh,
			get_gi_mode(),
			static_cast<RenderingServerEnums::ShadowCastingSetting>(get_shadow_casting()),
			get_render_layers_mask(),
			shadow_occluder_mesh
#ifdef TOOLS_ENABLED
			,
			shadow_occluder_mode
#endif
	);

	if (_material_override.is_valid()) {
		block.set_material_override(_material_override);
	}

	const uint64_t elapsed_us = component_clock.get_elapsed_microseconds();
	_stats.time_visual_attach_total_us += elapsed_us - material_us;
	_stats.time_apply_mesh_visual_total_us += elapsed_us;
}

void VoxelTerrain::apply_collision(VoxelMeshBlockVT &block, const VoxelMesher::Output &surfaces) {
	const ProfilingClock clock;
	zylann::godot::CollisionShapeBuildTimings timings;
	Ref<Shape3D> shape = make_collision_shape_from_mesher_output(surfaces, **_mesher, &timings);
	_stats.time_prepare_collision_faces_total_us += timings.prepare_faces_us;
	_stats.time_create_collision_resource_total_us += timings.create_resource_us;
	if (shape.is_valid()) {
		_stats.collision_surface_triangles_applied_total += surfaces.collision_surface.indices.size() / 3;
	}

	const ProfilingClock attach_clock;
	bool debug_collisions = false;
	if (is_inside_tree()) {
		const SceneTree *scene_tree = get_tree();
#if DEBUG_ENABLED
		if (shape.is_valid()) {
			zylann::godot::set_shape_3d_debug_color(**shape, zylann::godot::get_shape_3d_default_color(*scene_tree));
		}
#endif
		debug_collisions = scene_tree->is_debugging_collisions_hint();
	}
	const bool releasing = shape.is_null() && block.has_collision_shape();
	const void *previous_jolt = vwc_set_prepared_jolt(surfaces.collision_surface.prepared_jolt.get());
	block.set_collision_shape(shape, debug_collisions, this, _collision_margin);
	block.set_collision_layer(_collision_layer);
	block.set_collision_mask(_collision_mask);
	block.set_collision_enabled(true);
	block.set_parent_transform(get_global_transform());
	vwc_set_prepared_jolt(previous_jolt);
	block.collision_ready = true;
	block.collision_edit_priority = false;
	if (releasing) {
		_stats.time_release_collision_total_us += attach_clock.get_elapsed_microseconds();
	} else {
		_stats.time_attach_collision_total_us += attach_clock.get_elapsed_microseconds();
	}
	const uint64_t elapsed = clock.get_elapsed_microseconds();
	_stats.time_apply_mesh_collision_total_us += elapsed;
	_stats.collision_commit_max_us = math::max(_stats.collision_commit_max_us, elapsed);
	++_stats.collision_commits_total;
}

void VoxelTerrain::process_collision_queue(uint64_t budget_us) {
	if (!is_inside_tree() || get_world_3d().is_null() || _mesher.is_null()) {
		return;
	}
	const ProfilingClock clock;
	const uint64_t now = clock.time_before;
	const int mesh_size = get_mesh_block_size();
	const Transform3D world_to_local = get_global_transform().affine_inverse();
	struct Candidate {
		Vector3i position;
		int band;
		float distance_squared;
		uint64_t queued_us;
	};
	// One ordering pass per frame, with a bounded number of outstanding candidates (one per viewed block).
	StdVector<Vector3> centers;
	VoxelEngine::get_singleton().for_each_viewer([&](ViewerID, const VoxelEngine::Viewer &viewer) {
		if (viewer.require_collisions) {
			centers.push_back(world_to_local.xform(viewer.world_position) / mesh_size);
		}
	});
	StdVector<Candidate> order;
	order.reserve(_pending_collisions.size());
	_stats.collision_oldest_pending_us = 0;
	for (const auto &entry : _pending_collisions) {
		const VoxelMeshBlockVT *block = _mesh_map.get_block(entry.first);
		if (block == nullptr || block->mesh_revision != entry.second.revision || block->collision_viewers.get() == 0) {
			order.push_back({ entry.first, 3, 0.f, entry.second.queued_us });
			continue;
		}
		const Vector3 block_center = to_vec3(entry.first) + Vector3(0.5, 0.5, 0.5);
		float distance_squared = std::numeric_limits<float>::max();
		for (const Vector3 center : centers) {
			distance_squared = math::min(distance_squared, float(center.distance_squared_to(block_center)));
		}
		_stats.collision_oldest_pending_us = math::max(_stats.collision_oldest_pending_us, now - entry.second.queued_us);
		// Protect the viewer's immediate neighborhood first, then edits, then background collisions.
		const int band = distance_squared < 6.25f ? 0 : (block->collision_edit_priority ? 1 : 2);
		order.push_back({ entry.first, band, distance_squared, entry.second.queued_us });
	}
	std::sort(order.begin(), order.end(), [](const Candidate &a, const Candidate &b) {
		if (a.band != b.band) {
			return a.band < b.band;
		}
		if (a.distance_squared != b.distance_squared) {
			return a.distance_squared < b.distance_squared;
		}
		return a.queued_us < b.queued_us;
	});
	_stats.time_prioritize_collisions_total_us += clock.get_elapsed_microseconds();

	bool committed = false;
	for (const Candidate &candidate : order) {
		if (committed && clock.get_elapsed_microseconds() >= budget_us) {
			break;
		}
		const auto it = _pending_collisions.find(candidate.position);
		VoxelMeshBlockVT *block = _mesh_map.get_block(candidate.position);
		if (_generate_collisions && block != nullptr && block->mesh_revision == it->second.revision &&
				block->collision_viewers.get() > 0) {
			_stats.collision_wait_max_us = math::max(_stats.collision_wait_max_us, now - it->second.queued_us);
			apply_collision(*block, it->second.surfaces);
			committed = true;
		}
		_pending_collisions.erase(it);
	}
}

Ref<VoxelTool> VoxelTerrain::get_voxel_tool() {
	Ref<VoxelTool> vt = memnew(VoxelToolTerrain(this));
	const int used_channels_mask = get_used_channels_mask();
	// Auto-pick first used channel
	for (int channel = 0; channel < VoxelBuffer::MAX_CHANNELS; ++channel) {
		if ((used_channels_mask & (1 << channel)) != 0) {
			vt->set_channel(VoxelBuffer::ChannelId(channel));
			break;
		}
	}
	return vt;
}

void VoxelTerrain::set_bounds(Box3i box) {
	Box3i bounds_in_voxels =
			box.clipped(Box3i::from_center_extents(Vector3i(), Vector3iUtil::create(constants::MAX_VOLUME_EXTENT)));

	const int smallest_dimension = get_data_block_size();
	bounds_in_voxels.size = math::max(bounds_in_voxels.size, Vector3iUtil::create(smallest_dimension));

	// Round to block size
	bounds_in_voxels = bounds_in_voxels.snapped(get_data_block_size());

	_data->set_bounds(bounds_in_voxels);

	const unsigned int largest_dimension =
			static_cast<unsigned int>(math::max(math::max(box.size.x, box.size.y), box.size.z));
	if (largest_dimension > MAX_VIEW_DISTANCE_FOR_LARGE_VOLUME) {
		// Cap view distance to make sure you don't accidentally blow up memory when changing parameters
		if (_max_view_distance_voxels > MAX_VIEW_DISTANCE_FOR_LARGE_VOLUME) {
			_max_view_distance_voxels = math::min(_max_view_distance_voxels, MAX_VIEW_DISTANCE_FOR_LARGE_VOLUME);
			notify_property_list_changed();
		}
	}
	// TODO Editor gizmo bounds

	update_configuration_warnings();
}

Box3i VoxelTerrain::get_bounds() const {
	return _data->get_bounds();
}

void VoxelTerrain::set_multiplayer_synchronizer(VoxelTerrainMultiplayerSynchronizer *synchronizer) {
	_multiplayer_synchronizer = synchronizer;
}

const VoxelTerrainMultiplayerSynchronizer *VoxelTerrain::get_multiplayer_synchronizer() const {
	return _multiplayer_synchronizer;
}

bool VoxelTerrain::is_area_meshed(const Box3i &box_in_voxels) const {
	// This assumes we store mesh blocks even when there is no mesh
	const Box3i mesh_box = box_in_voxels.downscaled(get_mesh_block_size());
	return mesh_box.all_cells_match([this](Vector3i bpos) {
		const VoxelMeshBlockVT *block = _mesh_map.get_block(bpos);
		return block != nullptr && block->is_loaded;
	});
}

#ifdef TOOLS_ENABLED

void VoxelTerrain::get_configuration_warnings(PackedStringArray &warnings) const {
	VoxelNode::get_configuration_warnings(warnings);

#ifdef VOXEL_ENABLE_GPU
	if (get_generator_use_gpu()) {
		Ref<VoxelGenerator> generator = get_generator();
		if (generator.is_valid() && !generator->supports_shaders()) {
			warnings.append(String("`use_gpu_generation` is enabled, but {0} does not support running on the GPU.")
									.format(varray(generator->get_class())));
		}
	}
#endif

	if (get_bounds().is_empty()) {
		warnings.append(String("Terrain bounds have an empty size."));
	}
}

#endif

void VoxelTerrain::on_format_changed() {
	_on_stream_params_changed();
}

// DEBUG LAND

void VoxelTerrain::debug_set_draw_enabled(bool enabled) {
#ifdef TOOLS_ENABLED
	_debug_draw_enabled = enabled;
	if (_debug_draw_enabled) {
		if (is_inside_tree()) {
			_debug_renderer.set_world(is_visible_in_tree() ? *get_world_3d() : nullptr);
		}
	} else {
		_debug_renderer.clear();
		// _debug_mesh_update_items.clear();
		// _debug_edit_items.clear();
	}
#endif
}

bool VoxelTerrain::debug_is_draw_enabled() const {
#ifdef TOOLS_ENABLED
	return _debug_draw_enabled;
#else
	return false;
#endif
}

void VoxelTerrain::debug_set_draw_flag(DebugDrawFlag flag_index, bool enabled) {
#ifdef TOOLS_ENABLED
	ERR_FAIL_INDEX(flag_index, DEBUG_DRAW_FLAGS_COUNT);
	if (enabled) {
		_debug_draw_flags |= (1 << flag_index);
	} else {
		_debug_draw_flags &= ~(1 << flag_index);
	}
#endif
}

bool VoxelTerrain::debug_get_draw_flag(DebugDrawFlag flag_index) const {
#ifdef TOOLS_ENABLED
	ERR_FAIL_INDEX_V(flag_index, DEBUG_DRAW_FLAGS_COUNT, false);
	return (_debug_draw_flags & (1 << flag_index)) != 0;
#else
	return false;
#endif
}

void VoxelTerrain::debug_set_draw_shadow_occluders(bool enable) {
#ifdef TOOLS_ENABLED
	if (enable == _debug_draw_shadow_occluders) {
		return;
	}
	_debug_draw_shadow_occluders = enable;
	const RenderingServerEnums::ShadowCastingSetting mode = enable
			? RenderingServerEnums::SHADOW_CASTING_SETTING_ON
			: RenderingServerEnums::SHADOW_CASTING_SETTING_SHADOWS_ONLY;
	_mesh_map.for_each_block([mode](VoxelMeshBlockVT &block) {
		if (block.shadow_occluder.is_valid()) {
			block.shadow_occluder.set_cast_shadows_setting(mode);
		}
	});
#endif
}

bool VoxelTerrain::debug_get_draw_shadow_occluders() const {
#ifdef TOOLS_ENABLED
	return _debug_draw_shadow_occluders;
#else
	return false;
#endif
}

#ifdef TOOLS_ENABLED

void VoxelTerrain::process_debug_draw() {
	ZN_PROFILE_SCOPE();

	zylann::godot::DebugRenderer &dr = _debug_renderer;
	dr.begin();

	const Transform3D parent_transform = get_global_transform();

	// Volume bounds
	if (debug_get_draw_flag(DEBUG_DRAW_VOLUME_BOUNDS)) {
		const Box3i bounds_in_voxels = get_bounds();
		const float bounds_in_voxels_len = Vector3(bounds_in_voxels.size).length();

		if (bounds_in_voxels_len < 10000) {
			const Vector3 margin = Vector3(1, 1, 1) * bounds_in_voxels_len * 0.0025f;
			const Vector3 size = bounds_in_voxels.size;
			const Transform3D local_transform(
					Basis().scaled(size + margin * 2.f), Vector3(bounds_in_voxels.position) - margin
			);
			dr.draw_box(parent_transform * local_transform, Color(1, 1, 1));
		}
	}

	if (debug_get_draw_flag(DEBUG_DRAW_VISUAL_AND_COLLISION_BLOCKS)) {
		const int mesh_block_size = get_mesh_block_size();
		_mesh_map.for_each_block([&parent_transform, &dr, mesh_block_size](const VoxelMeshBlockVT &block) {
			Color8 color;
			const bool visual = block.is_visible();
			const bool collision = block.is_collision_enabled();
			if (visual && collision) {
				color = Color8(255, 255, 0, 255);
			} else if (visual) {
				color = Color8(0, 255, 0, 255);
			} else if (collision) {
				color = Color8(255, 0, 0, 255);
			} else {
				return;
			}
			const Vector3i voxel_pos = block.position * mesh_block_size;
			const Transform3D local_transform(
					Basis().scaled(Vector3(mesh_block_size, mesh_block_size, mesh_block_size)), voxel_pos
			);
			const Transform3D t = parent_transform * local_transform;
			dr.draw_box(t, color);
		});
	}

	if (debug_get_draw_flag(DEBUG_DRAW_VOXEL_METADATA)) {
		const int data_block_size = get_data_block_size();
		_data->for_each_block_at_lod_r(
				[&dr, parent_transform, data_block_size](const Vector3i &bpos, const VoxelDataBlock &block) {
					if (block.has_voxels()) {
						const VoxelBuffer &vb = block.get_voxels_const();
						const FlatMapMoveOnly<Vector3i, VoxelMetadata> &meta_map = vb.get_voxel_metadata();
						const Vector3i block_origin = bpos * data_block_size;

						for (auto it = meta_map.begin(); it != meta_map.end(); ++it) {
							const Vector3i rpos = it->key;
							const Transform3D local_transform(Basis(), to_vec3(block_origin + rpos));
							const Transform3D t = parent_transform * local_transform;
							dr.draw_box(t, Color8(255, 255, 0, 255));
						}
					}
				},
				0
		);
	}

	dr.end();
}

#endif

// BINDING LAND

Vector3i VoxelTerrain::_b_voxel_to_data_block(Vector3 pos) const {
	return _data->voxel_to_block(math::floor_to_int(pos));
}

Vector3i VoxelTerrain::_b_data_block_to_voxel(Vector3i pos) const {
	return _data->block_to_voxel(pos);
}

// Explicitly ask to save a block if it was modified
void VoxelTerrain::_b_save_block(Vector3i p_block_pos) {
	VoxelData::BlockToSave to_save;
	if (_data->consume_block_modifications(p_block_pos, to_save)) {
		_blocks_to_save.push_back(to_save);
	}
}

void VoxelTerrain::_b_set_bounds(AABB aabb) {
	ERR_FAIL_COND(!math::is_valid_size(aabb.size));
	set_bounds(Box3i(math::round_to_int(aabb.position), math::round_to_int(aabb.size)));
}

AABB VoxelTerrain::_b_get_bounds() const {
	const Box3i b = get_bounds();
	return AABB(b.position, b.size);
}

Variant VoxelTerrain::_b_collect_loaded_block_types(
		Vector3i p_block, PackedInt32Array p_types, int p_ignore_if_unedited
) const {
	ERR_FAIL_COND_V(p_types.is_empty() || p_types.size() > 16, PackedInt32Array());
	StdVector<int32_t> cells;
	const Span<const int32_t> types(p_types.ptr(), p_types.size());
	if (!_data->try_collect_loaded_block_types(p_block, types, p_ignore_if_unedited, cells)) {
		return Variant();
	}
	PackedInt32Array result;
	result.resize(cells.size());
	if (!cells.empty()) {
		std::copy(cells.begin(), cells.end(), result.ptrw());
	}
	return result;
}

bool VoxelTerrain::_b_try_set_block_data(Vector3i position, Ref<godot::VoxelBuffer> voxel_data) {
	ERR_FAIL_COND_V(voxel_data.is_null(), false);
	std::shared_ptr<VoxelBuffer> buffer = voxel_data->get_buffer_shared();

#ifdef DEBUG_ENABLED
	// It is not allowed to call this function at two different positions with the same voxel buffer
	const StringName &key = VoxelStringNames::get_singleton()._voxel_debug_vt_position;
	if (voxel_data->has_meta(key)) {
		const Vector3i meta_pos = voxel_data->get_meta(key);
		ERR_FAIL_COND_V_MSG(
				meta_pos != position,
				false,
				String("Setting the same {0} at different positions is not supported")
						.format(varray(godot::VoxelBuffer::get_class_static()))
		);
	} else {
		voxel_data->set_meta(key, position);
	}
#endif

	return try_set_block_data(position, buffer);
}

PackedInt32Array VoxelTerrain::_b_get_viewer_network_peer_ids_in_area(Vector3i area_origin, Vector3i area_size) const {
	static thread_local StdVector<ViewerID> s_ids;
	StdVector<ViewerID> &viewer_ids = s_ids;
	viewer_ids.clear();
	get_viewers_in_area(viewer_ids, Box3i(area_origin, area_size));

	PackedInt32Array peer_ids;
	peer_ids.resize(viewer_ids.size());
	// Using direct access because when compiling with GodotCpp the array access syntax is different, also it is a bit
	// faster
	int32_t *peer_ids_data = peer_ids.ptrw();
	ZN_ASSERT_RETURN_V(peer_ids_data != nullptr, peer_ids);
	for (size_t i = 0; i < viewer_ids.size(); ++i) {
		const int peer_id = VoxelEngine::get_singleton().get_viewer_network_peer_id(viewer_ids[i]);
		peer_ids_data[i] = peer_id;
	}

	return peer_ids;
}

bool VoxelTerrain::_b_is_area_meshed(AABB aabb) const {
	return is_area_meshed(Box3i(aabb.position, aabb.size));
}

bool VoxelTerrain::_b_is_area_visual_meshed(AABB aabb) const {
	const Box3i mesh_box = Box3i(aabb.position, aabb.size).downscaled(get_mesh_block_size());
	return !mesh_box.is_empty() && mesh_box.all_cells_match([this](Vector3i pos) {
		const VoxelMeshBlockVT *block = _mesh_map.get_block(pos);
		return block != nullptr && block->visual_loaded;
	});
}

bool VoxelTerrain::_b_is_area_collision_ready(AABB aabb) const {
	const Box3i box = Box3i(math::floor_to_int(aabb.position),
			math::ceil_to_int(aabb.position + aabb.size) - math::floor_to_int(aabb.position));
	return _generate_collisions && !box.is_empty() && box.downscaled(get_mesh_block_size()).all_cells_match([this](Vector3i pos) {
		const VoxelMeshBlockVT *block = _mesh_map.get_block(pos);
		return block != nullptr && block->collision_ready;
	});
}

void VoxelTerrain::_bind_methods() {
	ClassDB::bind_method(D_METHOD("set_data_block_apply_budget_enabled", "enabled"),
			&VoxelTerrain::set_data_block_apply_budget_enabled);
	ClassDB::bind_method(D_METHOD("is_data_block_apply_budget_enabled"),
			&VoxelTerrain::is_data_block_apply_budget_enabled);
	ClassDB::bind_method(D_METHOD("set_visual_view_budget_enabled", "enabled"), &VoxelTerrain::set_visual_view_budget_enabled);
	ClassDB::bind_method(D_METHOD("is_visual_view_budget_enabled"), &VoxelTerrain::is_visual_view_budget_enabled);
	using Self = VoxelTerrain;

	ClassDB::bind_method(D_METHOD("set_material_override", "material"), &Self::set_material_override);
	ClassDB::bind_method(D_METHOD("get_material_override"), &Self::get_material_override);

	ClassDB::bind_method(D_METHOD("set_max_view_distance", "distance_in_voxels"), &Self::set_max_view_distance);
	ClassDB::bind_method(D_METHOD("set_authoring_viewer", "viewer"), &Self::set_authoring_viewer);
	ClassDB::bind_method(D_METHOD("get_max_view_distance"), &Self::get_max_view_distance);

	ClassDB::bind_method(
			D_METHOD("set_block_enter_notification_enabled", "enabled"), &Self::set_block_enter_notification_enabled
	);
	ClassDB::bind_method(D_METHOD("is_block_enter_notification_enabled"), &Self::is_block_enter_notification_enabled);

	ClassDB::bind_method(
			D_METHOD("set_area_edit_notification_enabled", "enabled"), &Self::set_area_edit_notification_enabled
	);
	ClassDB::bind_method(D_METHOD("is_area_edit_notification_enabled"), &Self::is_area_edit_notification_enabled);

	ClassDB::bind_method(D_METHOD("get_generate_collisions"), &Self::get_generate_collisions);
	ClassDB::bind_method(D_METHOD("set_generate_collisions", "enabled"), &Self::set_generate_collisions);

	ClassDB::bind_method(D_METHOD("get_collision_layer"), &Self::get_collision_layer);
	ClassDB::bind_method(D_METHOD("set_collision_layer", "layer"), &Self::set_collision_layer);

	ClassDB::bind_method(D_METHOD("get_collision_mask"), &Self::get_collision_mask);
	ClassDB::bind_method(D_METHOD("set_collision_mask", "mask"), &Self::set_collision_mask);

	ClassDB::bind_method(D_METHOD("get_collision_margin"), &Self::get_collision_margin);
	ClassDB::bind_method(D_METHOD("set_collision_margin", "margin"), &Self::set_collision_margin);

	ClassDB::bind_method(D_METHOD("voxel_to_data_block", "voxel_pos"), &Self::_b_voxel_to_data_block);
	ClassDB::bind_method(D_METHOD("data_block_to_voxel", "block_pos"), &Self::_b_data_block_to_voxel);

	ClassDB::bind_method(D_METHOD("get_data_block_size"), &Self::get_data_block_size);

	ClassDB::bind_method(D_METHOD("get_mesh_block_size"), &Self::get_mesh_block_size);
	ClassDB::bind_method(D_METHOD("set_mesh_block_size", "size"), &Self::set_mesh_block_size);

	ClassDB::bind_method(D_METHOD("get_statistics"), &Self::_b_get_statistics);

	ClassDB::bind_method(D_METHOD("save_block", "position"), &Self::_b_save_block);

	ClassDB::bind_method(D_METHOD("set_automatic_loading_enabled", "enable"), &Self::set_automatic_loading_enabled);
	ClassDB::bind_method(D_METHOD("is_automatic_loading_enabled"), &Self::is_automatic_loading_enabled);

#ifdef VOXEL_ENABLE_GPU
	ClassDB::bind_method(D_METHOD("set_generator_use_gpu", "enable"), &Self::set_generator_use_gpu);
	ClassDB::bind_method(D_METHOD("get_generator_use_gpu"), &Self::get_generator_use_gpu);
#endif

	// TODO Rename `_voxel_bounds`
	ClassDB::bind_method(D_METHOD("set_bounds", "bounds"), &Self::_b_set_bounds);
	ClassDB::bind_method(D_METHOD("get_bounds"), &Self::_b_get_bounds);

	ClassDB::bind_method(D_METHOD("try_set_block_data", "position", "voxels"), &Self::_b_try_set_block_data);
	ClassDB::bind_method(
			D_METHOD("collect_loaded_block_types", "block", "types", "ignore_if_unedited"),
			&Self::_b_collect_loaded_block_types,
			DEFVAL(-1)
	);

	ClassDB::bind_method(
			D_METHOD("get_viewer_network_peer_ids_in_area", "area_origin", "area_size"),
			&Self::_b_get_viewer_network_peer_ids_in_area
	);

	ClassDB::bind_method(D_METHOD("has_data_block", "block_position"), &Self::has_data_block);
	ClassDB::bind_method(D_METHOD("is_area_meshed", "area_in_voxels"), &Self::_b_is_area_meshed);
	ClassDB::bind_method(D_METHOD("is_area_visual_meshed", "area_in_voxels"), &Self::_b_is_area_visual_meshed);
	ClassDB::bind_method(D_METHOD("is_area_collision_ready", "area_in_voxels"), &Self::_b_is_area_collision_ready);
	ClassDB::bind_method(D_METHOD("set_collision_view_distance", "distance"), &Self::set_collision_view_distance);
	ClassDB::bind_method(D_METHOD("get_collision_view_distance"), &Self::get_collision_view_distance);
	ClassDB::bind_method(D_METHOD("set_collision_submission_budget_enabled", "enabled"), &Self::set_collision_submission_budget_enabled);
	ClassDB::bind_method(D_METHOD("is_collision_submission_budget_enabled"), &Self::is_collision_submission_budget_enabled);

	ClassDB::bind_method(D_METHOD("debug_set_draw_enabled", "enabled"), &Self::debug_set_draw_enabled);
	ClassDB::bind_method(D_METHOD("debug_is_draw_enabled"), &Self::debug_is_draw_enabled);
	ClassDB::bind_method(D_METHOD("debug_set_draw_flag", "flag_index", "enabled"), &Self::debug_set_draw_flag);
	ClassDB::bind_method(D_METHOD("debug_get_draw_flag", "flag_index"), &Self::debug_get_draw_flag);

	ClassDB::bind_method(
			D_METHOD("debug_set_draw_shadow_occluders", "enabled"), &Self::debug_set_draw_shadow_occluders
	);
	ClassDB::bind_method(D_METHOD("debug_get_draw_shadow_occluders"), &Self::debug_get_draw_shadow_occluders);

#ifdef ZN_GODOT
	GDVIRTUAL_BIND(_on_data_block_entered, "info");
	GDVIRTUAL_BIND(_on_area_edited, "area_origin", "area_size");
#endif

	ADD_GROUP("Bounds", "");

	ADD_PROPERTY(PropertyInfo(Variant::AABB, "bounds"), "set_bounds", "get_bounds");
	ADD_PROPERTY(PropertyInfo(Variant::INT, "max_view_distance"), "set_max_view_distance", "get_max_view_distance");

	ADD_GROUP("Collisions", "");

	ADD_PROPERTY(
			PropertyInfo(Variant::BOOL, "generate_collisions"), "set_generate_collisions", "get_generate_collisions"
	);
	ADD_PROPERTY(
			PropertyInfo(Variant::INT, "collision_layer", PROPERTY_HINT_LAYERS_3D_PHYSICS),
			"set_collision_layer",
			"get_collision_layer"
	);
	ADD_PROPERTY(
			PropertyInfo(Variant::INT, "collision_mask", PROPERTY_HINT_LAYERS_3D_PHYSICS),
			"set_collision_mask",
			"get_collision_mask"
	);
	ADD_PROPERTY(PropertyInfo(Variant::FLOAT, "collision_margin"), "set_collision_margin", "get_collision_margin");

	ADD_GROUP("Materials", "");

	ADD_PROPERTY(
			PropertyInfo(
					Variant::OBJECT,
					"material_override",
					PROPERTY_HINT_RESOURCE_TYPE,
					zylann::godot::MATERIAL_3D_PROPERTY_HINT_STRING
			),
			"set_material_override",
			"get_material_override"
	);

	ADD_GROUP("Networking", "");

	ADD_PROPERTY(
			PropertyInfo(Variant::BOOL, "block_enter_notification_enabled"),
			"set_block_enter_notification_enabled",
			"is_block_enter_notification_enabled"
	);

	ADD_PROPERTY(
			PropertyInfo(Variant::BOOL, "area_edit_notification_enabled"),
			"set_area_edit_notification_enabled",
			"is_area_edit_notification_enabled"
	);

	// This may be set to false in multiplayer designs where the server is the one sending the blocks
	ADD_PROPERTY(
			PropertyInfo(Variant::BOOL, "automatic_loading_enabled"),
			"set_automatic_loading_enabled",
			"is_automatic_loading_enabled"
	);

	ADD_GROUP("Advanced", "");

	ADD_PROPERTY(PropertyInfo(Variant::INT, "mesh_block_size"), "set_mesh_block_size", "get_mesh_block_size");
#ifdef VOXEL_ENABLE_GPU
	ADD_PROPERTY(PropertyInfo(Variant::BOOL, "use_gpu_generation"), "set_generator_use_gpu", "get_generator_use_gpu");
#endif

	ADD_GROUP("Debug", "debug_");

	// Debug drawing is not persistent

	BIND_ENUM_CONSTANT(DEBUG_DRAW_VOLUME_BOUNDS);
	BIND_ENUM_CONSTANT(DEBUG_DRAW_VISUAL_AND_COLLISION_BLOCKS);
	BIND_ENUM_CONSTANT(DEBUG_DRAW_VOXEL_METADATA);
	BIND_ENUM_CONSTANT(DEBUG_DRAW_FLAGS_COUNT);

	ADD_PROPERTY(
			PropertyInfo(Variant::BOOL, "debug_draw_enabled", PROPERTY_HINT_NONE, "", PROPERTY_USAGE_EDITOR),
			"debug_set_draw_enabled",
			"debug_is_draw_enabled"
	);

#define ADD_DEBUG_DRAW_FLAG(m_name, m_flag)                                                                            \
	ADD_PROPERTYI(                                                                                                     \
			PropertyInfo(Variant::BOOL, m_name, PROPERTY_HINT_NONE, "", PROPERTY_USAGE_EDITOR),                        \
			"debug_set_draw_flag",                                                                                     \
			"debug_get_draw_flag",                                                                                     \
			m_flag                                                                                                     \
	);

	ADD_DEBUG_DRAW_FLAG("debug_draw_volume_bounds", DEBUG_DRAW_VOLUME_BOUNDS);
	ADD_DEBUG_DRAW_FLAG("debug_draw_visual_and_collision_blocks", DEBUG_DRAW_VISUAL_AND_COLLISION_BLOCKS);
	ADD_DEBUG_DRAW_FLAG("debug_draw_voxel_metadata", DEBUG_DRAW_VOXEL_METADATA);

	ADD_PROPERTY(
			PropertyInfo(Variant::BOOL, "debug_draw_shadow_occluders", PROPERTY_HINT_NONE, "", PROPERTY_USAGE_EDITOR),
			"debug_set_draw_shadow_occluders",
			"debug_get_draw_shadow_occluders"
	);

	// TODO Add back access to block, but with an API securing multithreaded access
	ADD_SIGNAL(MethodInfo("block_loaded", PropertyInfo(Variant::VECTOR3I, "position")));
	ADD_SIGNAL(MethodInfo("block_unloaded", PropertyInfo(Variant::VECTOR3I, "position")));

	ADD_SIGNAL(MethodInfo("mesh_block_entered", PropertyInfo(Variant::VECTOR3I, "position")));
	ADD_SIGNAL(MethodInfo("mesh_block_exited", PropertyInfo(Variant::VECTOR3I, "position")));
	ADD_SIGNAL(MethodInfo("mesh_blocks_exited", PropertyInfo(Variant::ARRAY, "positions")));
	ADD_SIGNAL(MethodInfo("visual_mesh_block_entered", PropertyInfo(Variant::VECTOR3I, "position")));
	ADD_SIGNAL(MethodInfo("visual_mesh_blocks_exited", PropertyInfo(Variant::ARRAY, "positions")));
}

} // namespace zylann::voxel
