/*
 * beemufb: frames from a program in the guest to beemu's window, through
 * memory and nothing else.
 *
 * There is no device and no driver. The guest's memory is the host's
 * already: beemu maps all of it. What the host lacks is a way to know which
 * pages a program meant for it, since a program's memory is scattered
 * across the machine's and nothing outside the guest's kernel knows where.
 * So every page of the region says so itself: it begins with a tag naming
 * the region and the page's place in it. beemu reads the first bytes of
 * every page of the guest's memory, collects the ones that carry the tag,
 * and has the region.
 *
 * The layout, in 4096-byte pages:
 *
 *   every page:  struct bfb_tag (32 bytes), then 4064 bytes of payload
 *   page 0:      payload begins with struct bfb_header
 *   then:        `shape_pages` pages for the pointer's picture
 *   then:        `buffers` frame buffers, each a whole number of pages,
 *                each frame's bytes laid end to end through the payloads
 *
 * The pointer travels beside the frames, not in them. A frame is some
 * frames old by the time it has been captured, composed and read back, and
 * a pointer drawn into it is that late too, which the hand notices at once.
 * So where the pointer is goes into the header as often as the sender cares
 * to say, and what it looks like goes into pages of its own; the reader
 * draws it over whatever frame it has. The picture is given twice, drawn on
 * black and drawn on white, because a pointer may invert what is under it
 * and no single picture can say so: from what is underneath, d, a pixel
 * comes out as b + d * (w - b) / 255.
 *
 * A frame is written into the buffer after the one last published, each
 * page's tag stamped with the frame's number before its bytes are touched,
 * and then the header's `latest` is set to that number. A reader copies the
 * buffer `latest % buffers` and checks each page's stamp after copying it:
 * a stamp that is not `latest` is a page already being reused, or a page
 * the guest's kernel has moved elsewhere, and the frame is not shown.
 *
 * Frames are packed: rows follow one another with no padding. BGRX is four
 * bytes a pixel; NV12 is a plane of luma, then a half-height plane of
 * interleaved chroma; I420 is luma, then the two chroma planes, each half
 * as wide and half as high.
 */
#ifndef BEEMUFB_H
#define BEEMUFB_H

#include <stddef.h>
#include <stdint.h>

#define BFB_PAGE 4096u
#define BFB_TAG_BYTES 32u
#define BFB_PAYLOAD (BFB_PAGE - BFB_TAG_BYTES)

/* "BEEMUFB1", as the bytes lie in memory: the last letter is the top byte.
 * (Written once with two letters transposed, which no compiler minds and
 * no reader finds.) */
#define BFB_MAGIC 0x314246554D454542ull

#define BFB_FOURCC(a, b, c, d) \
	((uint32_t)(a) | ((uint32_t)(b) << 8) | ((uint32_t)(c) << 16) | ((uint32_t)(d) << 24))
#define BFB_BGRX BFB_FOURCC('B', 'G', 'R', 'X')
#define BFB_NV12 BFB_FOURCC('N', 'V', '1', '2')
#define BFB_I420 BFB_FOURCC('I', '4', '2', '0')

struct bfb_tag {
	uint64_t magic;
	/* When the region was made, so that of two regions found — one left
	 * behind by a program that died — the reader takes the later. */
	uint64_t session;
	uint32_t index; /* this page's place in the region */
	uint32_t pages; /* how many pages the region has */
	uint32_t stamp; /* the frame last written into this page */
	uint32_t reserved;
};

/* The largest pointer picture carried, each way. A larger one is cut. */
#define BFB_SHAPE_MAX 128u

struct bfb_header {
	uint32_t version; /* 2 */
	uint32_t format;  /* a BFB_* fourcc */
	uint32_t width;
	uint32_t height;
	uint32_t frame_bytes;  /* one packed frame */
	uint32_t buffers;      /* how many frame buffers follow */
	uint32_t buffer_pages; /* pages in each */
	uint32_t shape_pages;  /* pages of pointer picture before them */
	uint64_t latest; /* the newest whole frame; 0 before the first */
	/* Where the pointer's tip is, in the frame's pixels: x in the low
	 * half and y in the high, both signed, written as one. */
	uint64_t pointer_at;
	uint32_t pointer_showing;
	/* Counts changes of picture: odd while one is being written. */
	uint32_t shape_serial;
	uint32_t shape_width;
	uint32_t shape_height;
	int32_t shape_hot_x; /* which pixel of the picture is the tip */
	int32_t shape_hot_y;
};

struct bfb;

/* Make a region for frames of this shape. NULL if memory is refused. */
struct bfb *bfb_open(uint32_t format, uint32_t width, uint32_t height);

/* How many bytes one packed frame of a format and size is; 0 if the format
 * is not one of the above. */
uint32_t bfb_frame_bytes(uint32_t format, uint32_t width, uint32_t height);

/* Write one frame: begin, any number of writes adding up to at most a
 * frame, end. Rows with padding are written a row at a time. */
void bfb_begin(struct bfb *b);
void bfb_write(struct bfb *b, const void *bytes, size_t n);
void bfb_end(struct bfb *b);

/* The same frame written by several threads at once, for when one cannot
 * copy a frame in the time a frame lasts. Between begin and end, each
 * thread writes its own share with bfb_write_at; bfb_share says where share
 * `part` of `parts` starts (and, for part == parts, where the frame ends).
 * Shares begin on page boundaries, so no page has two writers: a page's
 * stamp is set by whoever writes its first byte, and a reader relies on
 * that happening before any byte of the page changes. When every share is
 * in, bfb_wrote says how much that was, and bfb_end publishes. */
uint32_t bfb_share(const struct bfb *b, uint32_t part, uint32_t parts);
void bfb_write_at(struct bfb *b, uint32_t offset, const void *bytes, size_t n);
void bfb_wrote(struct bfb *b, uint32_t bytes);

/* Say where the pointer's tip is, in the frame's pixels, and whether the
 * pointer is showing. As often as wanted, from any one thread. */
void bfb_pointer(struct bfb *b, int32_t x, int32_t y, int showing);

/* Give the pointer's picture: `width` by `height` pixels of blue, green,
 * red and a spare byte, as drawn on black and as drawn on white. From the
 * same thread as bfb_pointer. */
void bfb_shape(struct bfb *b, uint32_t width, uint32_t height, int32_t hot_x, int32_t hot_y,
	       const uint8_t *on_black, const uint8_t *on_white);

/* Give the region back, with its tags wiped so nothing finds it again. */
void bfb_close(struct bfb *b);

#endif
