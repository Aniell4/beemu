/*
 * beemufb-pattern: a moving test picture, to try the path from guest
 * memory to beemu's window with nothing else involved.
 *
 *   beemufb-pattern [width height [frames-a-second [seconds [format]]]]
 *
 * A grey field with a white bar that crosses it once a second and a
 * column of blocks counting the frame number in binary down the left edge,
 * so a dropped, repeated or torn frame can be seen for what it is. The
 * format is bgrx (the default), nv12 or i420.
 */
#include "beemufb.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <windows.h>

static uint8_t luma_at(uint32_t x, uint32_t y, uint32_t w, uint32_t h, uint64_t frame, uint32_t fps)
{
	uint32_t bar = (uint32_t)((frame % fps) * w / fps);
	if (x >= bar && x < bar + w / 64 + 2)
		return 235;
	if (x < 48) {
		uint32_t bit = y / (h / 16 + 1);
		return (frame >> bit) & 1 ? 235 : 16;
	}
	return (uint8_t)(64 + (x * 96 / w));
}

int main(int argc, char **argv)
{
	uint32_t w = argc > 2 ? (uint32_t)atoi(argv[1]) : 1920;
	uint32_t h = argc > 2 ? (uint32_t)atoi(argv[2]) : 1080;
	uint32_t fps = argc > 3 ? (uint32_t)atoi(argv[3]) : 240;
	uint32_t seconds = argc > 4 ? (uint32_t)atoi(argv[4]) : 20;
	const char *name = argc > 5 ? argv[5] : "bgrx";
	uint32_t format = !strcmp(name, "nv12") ? BFB_NV12 : !strcmp(name, "i420") ? BFB_I420 : BFB_BGRX;
	if (!w || !h || !fps)
		return 2;

	struct bfb *b = bfb_open(format, w, h);
	if (!b) {
		fprintf(stderr, "no memory for a %ux%u region\n", w, h);
		return 1;
	}
	uint8_t *row = malloc((size_t)w * 4);
	uint32_t cw = (w + 1) / 2, ch = (h + 1) / 2;

	LARGE_INTEGER freq, start, now;
	QueryPerformanceFrequency(&freq);
	QueryPerformanceCounter(&start);
	printf("%ux%u %s at %u a second for %u s\n", w, h, name, fps, seconds);

	for (uint64_t frame = 1; frame <= (uint64_t)fps * seconds; frame++) {
		bfb_begin(b);
		if (format == BFB_BGRX) {
			for (uint32_t y = 0; y < h; y++) {
				for (uint32_t x = 0; x < w; x++) {
					uint8_t v = luma_at(x, y, w, h, frame, fps);
					row[x * 4] = v;
					row[x * 4 + 1] = v;
					row[x * 4 + 2] = v;
					row[x * 4 + 3] = 0;
				}
				bfb_write(b, row, (size_t)w * 4);
			}
		} else {
			for (uint32_t y = 0; y < h; y++) {
				for (uint32_t x = 0; x < w; x++)
					row[x] = luma_at(x, y, w, h, frame, fps);
				bfb_write(b, row, w);
			}
			/* No colour: chroma at its midpoint, however it is laid out. */
			memset(row, 128, (size_t)cw * 2);
			if (format == BFB_NV12) {
				for (uint32_t y = 0; y < ch; y++)
					bfb_write(b, row, (size_t)cw * 2);
			} else {
				for (uint32_t y = 0; y < ch * 2; y++)
					bfb_write(b, row, cw);
			}
		}
		bfb_end(b);

		/* Keep to the clock rather than to how long drawing took. */
		for (;;) {
			QueryPerformanceCounter(&now);
			double due = (double)frame / fps;
			double at = (double)(now.QuadPart - start.QuadPart) / (double)freq.QuadPart;
			if (at >= due)
				break;
			if (due - at > 0.002)
				Sleep(1);
		}
	}
	QueryPerformanceCounter(&now);
	printf("done in %.2f s\n", (double)(now.QuadPart - start.QuadPart) / (double)freq.QuadPart);
	bfb_close(b);
	free(row);
	return 0;
}
