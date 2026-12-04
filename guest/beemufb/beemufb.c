/* See beemufb.h. */
#include "beemufb.h"

#include <stdlib.h>
#include <string.h>
#include <windows.h>

/* Frame buffers in a region. Three, so that a reader which begins copying
 * the newest just as the writer starts the next has two whole frame times
 * before the one it is reading is written over. */
#define BFB_BUFFERS 3u

struct bfb {
	uint8_t *base;
	uint32_t pages;
	uint32_t buffer_pages;
	uint32_t frame_bytes;
	uint64_t latest;
	/* The frame being written: its number, and how far into it. */
	uint64_t writing;
	uint32_t written;
};

static struct bfb_tag *tag_of(struct bfb *b, uint32_t page)
{
	return (struct bfb_tag *)(b->base + (size_t)page * BFB_PAGE);
}

static struct bfb_header *header_of(struct bfb *b)
{
	return (struct bfb_header *)(b->base + BFB_TAG_BYTES);
}

uint32_t bfb_frame_bytes(uint32_t format, uint32_t width, uint32_t height)
{
	uint64_t n;
	switch (format) {
	case BFB_BGRX:
		n = (uint64_t)width * height * 4;
		break;
	case BFB_NV12:
	case BFB_I420:
		/* Chroma is half the size each way, rounded up. */
		n = (uint64_t)width * height +
		    2ull * ((width + 1) / 2) * ((height + 1) / 2);
		break;
	default:
		return 0;
	}
	return n > 0x40000000ull ? 0 : (uint32_t)n;
}

struct bfb *bfb_open(uint32_t format, uint32_t width, uint32_t height)
{
	uint32_t frame_bytes = bfb_frame_bytes(format, width, height);
	if (!frame_bytes)
		return NULL;

	struct bfb *b = calloc(1, sizeof(*b));
	if (!b)
		return NULL;
	b->frame_bytes = frame_bytes;
	b->buffer_pages = (frame_bytes + BFB_PAYLOAD - 1) / BFB_PAYLOAD;
	b->pages = 1 + BFB_BUFFERS * b->buffer_pages;
	size_t bytes = (size_t)b->pages * BFB_PAGE;

	b->base = VirtualAlloc(NULL, bytes, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
	if (!b->base) {
		free(b);
		return NULL;
	}

	/* Keep the pages in memory. A page the kernel has written out to the
	 * page file is a page the host finds stale, or not at all. Locking
	 * that much needs the working set raised first; if either is refused
	 * the region still works for as long as its pages happen to stay,
	 * which, being written every frame, is nearly always. */
	SIZE_T lo, hi;
	HANDLE self = GetCurrentProcess();
	if (GetProcessWorkingSetSize(self, &lo, &hi))
		SetProcessWorkingSetSize(self, lo + bytes + (16u << 20), hi + bytes + (32u << 20));
	VirtualLock(b->base, bytes);

	FILETIME now;
	GetSystemTimeAsFileTime(&now);
	uint64_t session = ((uint64_t)now.dwHighDateTime << 32) | now.dwLowDateTime;

	/* The header before the tags: a reader that finds the tags must find
	 * a header already there. */
	struct bfb_header *h = header_of(b);
	h->version = 1;
	h->format = format;
	h->width = width;
	h->height = height;
	h->frame_bytes = frame_bytes;
	h->buffers = BFB_BUFFERS;
	h->buffer_pages = b->buffer_pages;
	h->latest = 0;
	for (uint32_t i = 0; i < b->pages; i++) {
		struct bfb_tag *t = tag_of(b, i);
		t->session = session;
		t->index = i;
		t->pages = b->pages;
		t->stamp = 0;
		t->magic = BFB_MAGIC;
	}
	return b;
}

void bfb_begin(struct bfb *b)
{
	b->writing = b->latest + 1;
	b->written = 0;
}

void bfb_write(struct bfb *b, const void *bytes, size_t n)
{
	const uint8_t *src = bytes;
	uint32_t first = 1 + (uint32_t)(b->writing % BFB_BUFFERS) * b->buffer_pages;
	while (n && b->written < b->frame_bytes) {
		uint32_t page = b->written / BFB_PAYLOAD;
		uint32_t at = b->written % BFB_PAYLOAD;
		size_t room = BFB_PAYLOAD - at;
		size_t left = b->frame_bytes - b->written;
		size_t take = n < room ? n : room;
		if (take > left)
			take = left;
		struct bfb_tag *t = tag_of(b, first + page);
		/* The stamp before the bytes: a reader checks it after copying
		 * the page, and must find it changed if the bytes may have. */
		if (at == 0)
			t->stamp = (uint32_t)b->writing;
		memcpy((uint8_t *)t + BFB_TAG_BYTES + at, src, take);
		src += take;
		n -= take;
		b->written += (uint32_t)take;
	}
}

void bfb_end(struct bfb *b)
{
	/* Only a whole frame is published. */
	if (b->written != b->frame_bytes)
		return;
	b->latest = b->writing;
	/* One aligned eight-byte store: a reader sees the old number or the
	 * new, never half of each. */
	InterlockedExchange64((volatile LONG64 *)&header_of(b)->latest, (LONG64)b->latest);
}

void bfb_close(struct bfb *b)
{
	if (!b)
		return;
	for (uint32_t i = 0; i < b->pages; i++)
		tag_of(b, i)->magic = 0;
	VirtualFree(b->base, 0, MEM_RELEASE);
	free(b);
}
