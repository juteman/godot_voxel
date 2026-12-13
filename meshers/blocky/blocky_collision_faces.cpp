#include "blocky_collision_faces.h"
#include "../../util/math/conv.h"
#include "../../util/profiling.h"
#include <algorithm>
#include <cstdlib>
#ifdef _MSC_VER
#include <intrin.h>
#endif

namespace zylann::voxel::blocky {
namespace {

// Only called with nonzero masks.
int first_set_bit(uint32_t mask) {
#ifdef _MSC_VER
	unsigned long index;
	_BitScanForward(&index, mask);
	return index;
#else
	return __builtin_ctz(mask);
#endif
}

void append_rectangle(
		VoxelMesher::Output::CollisionSurface &surface,
		unsigned int side,
		Vector3i cell,
		int width,
		int height
) {
	const int axis = side / 2;
	const int u_axis = (axis + 1) % 3;
	const int v_axis = (axis + 2) % 3;
	Vector3i corners[4];
	for (int i = 0; i < 4; ++i) {
		const Vector3f &unit_corner = Cube::g_corner_position[Cube::g_side_corners[side][i]];
		corners[i] = cell;
		corners[i][axis] += static_cast<int>(unit_corner[axis]);
		corners[i][u_axis] += static_cast<int>(unit_corner[u_axis]) * width;
		corners[i][v_axis] += static_cast<int>(unit_corner[v_axis]) * height;
	}

	const int first = surface.positions.size();
	if (width == 1 && height == 1) {
		for (const Vector3i &corner : corners) {
			surface.positions.push_back(to_vec3f(corner));
		}
		for (int index : Cube::g_side_quad_triangles[side]) {
			surface.indices.push_back(first + index);
		}
		return;
	}

	// Preserve every unit-length boundary edge, including alongside special models and across mesh blocks.
	// A two-triangle rectangle would create T-junctions where Jolt expects matching edges.
	const int perimeter = 2 * (width + height);
	surface.positions.push_back(to_vec3f(corners[0] + corners[2]) * 0.5f);
	for (int i = 0; i < 4; ++i) {
		const Vector3i edge = corners[(i + 1) % 4] - corners[i];
		const int length = std::abs(edge[u_axis]) + std::abs(edge[v_axis]);
		const Vector3i step = edge / length;
		Vector3i point = corners[i];
		for (int j = 0; j < length; ++j) {
			surface.positions.push_back(to_vec3f(point));
			point += step;
		}
	}
	for (int i = 0; i < perimeter; ++i) {
		surface.indices.push_back(first);
		surface.indices.push_back(first + 1 + (i + 1 == perimeter ? 0 : i + 1));
		surface.indices.push_back(first + 1 + i);
	}
}

} // namespace

void CollisionFaces::reset(Vector3i size) {
	_size = size;
	std::fill_n(_used_planes, Cube::SIDE_COUNT, 0);
}

void CollisionFaces::add(unsigned int side, Vector3i cell) {
	const int axis = side / 2;
	const int plane = cell[axis];
	const int u = cell[(axis + 1) % 3];
	const int v_axis = (axis + 2) % 3;
	const uint32_t plane_bit = uint32_t(1) << plane;
	uint32_t *rows = _rows[side][plane];
	if ((_used_planes[side] & plane_bit) == 0) {
		_used_planes[side] |= plane_bit;
		std::fill_n(rows, _size[v_axis], 0);
	}
	rows[cell[v_axis]] |= uint32_t(1) << u;
}

void CollisionFaces::append_to(VoxelMesher::Output::CollisionSurface &surface) {
	ZN_PROFILE_SCOPE();
	for (unsigned int side = 0; side < Cube::SIDE_COUNT; ++side) {
		const int axis = side / 2;
		const int u_axis = (axis + 1) % 3;
		const int v_axis = (axis + 2) % 3;
		uint32_t planes = _used_planes[side];
		while (planes != 0) {
			const int plane = first_set_bit(planes);
			planes &= planes - 1;
			uint32_t *rows = _rows[side][plane];
			for (int v = 0; v < _size[v_axis]; ++v) {
				while (rows[v] != 0) {
					const int u = first_set_bit(rows[v]);
					const uint32_t remaining = ~(rows[v] >> u);
					const int width = remaining == 0 ? MAX_SIZE : first_set_bit(remaining);
					const uint32_t run = static_cast<uint32_t>(((uint64_t(1) << width) - 1) << u);
					int end = v + 1;
					while (end < _size[v_axis] && (rows[end] & run) == run) {
						++end;
					}
					Vector3i cell;
					cell[axis] = plane;
					const int height = end - v;
					if (width + height < width * height) {
						for (int row = v; row < end; ++row) {
							rows[row] &= ~run;
						}
						cell[u_axis] = u;
						cell[v_axis] = v;
						append_rectangle(surface, side, cell, width, height);
					} else {
						// Leave lower rows available for potentially wider rectangles.
						rows[v] &= ~run;
						cell[v_axis] = v;
						for (int column = u; column < u + width; ++column) {
							cell[u_axis] = column;
							append_rectangle(surface, side, cell, 1, 1);
						}
					}
				}
			}
		}
	}
}

} // namespace zylann::voxel::blocky
