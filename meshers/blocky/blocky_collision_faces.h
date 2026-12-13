#ifndef ZN_VOXEL_BLOCKY_COLLISION_FACES_H
#define ZN_VOXEL_BLOCKY_COLLISION_FACES_H

#include "../../constants/cube_tables.h"
#include "../voxel_mesher.h"

namespace zylann::voxel::blocky {

// A cell per exposed unit cube face. Each row fits in one word for the terrain's 16- and 32-voxel blocks.
class CollisionFaces {
public:
	static constexpr int MAX_SIZE = 32;

	void reset(Vector3i size);
	void add(unsigned int side, Vector3i cell);
	void append_to(VoxelMesher::Output::CollisionSurface &surface);

private:
	Vector3i _size;
	uint32_t _used_planes[Cube::SIDE_COUNT];
	uint32_t _rows[Cube::SIDE_COUNT][MAX_SIZE][MAX_SIZE];
};

} // namespace zylann::voxel::blocky

#endif // ZN_VOXEL_BLOCKY_COLLISION_FACES_H
