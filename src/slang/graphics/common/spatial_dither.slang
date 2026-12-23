#ifndef OA_SPATIAL_DITHER_SLANG
#define OA_SPATIAL_DITHER_SLANG

// OA C++ drawCanvasGrid.slang spatialDither, mechanically adapted to Rust OA.
float spatial_dither(uint2 coordinate) {
	uint value = coordinate.x + coordinate.y * 65537U;
	value = (value ^ 61U) ^ (value >> 16U);
	value *= 9U;
	value ^= value >> 4U;
	value *= 0x27d4eb2dU;
	value ^= value >> 15U;
	return float(value & 255U) / 255.0 - 0.5;
}

#endif
