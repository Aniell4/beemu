/*
 * obs-beemu: an OBS output that hands every frame OBS composes to beemu's
 * window, through guest memory (see ../beemufb/beemufb.h).
 *
 * Why OBS. The guest's screen is driven by the basic display driver, which
 * is given finished frames sixty times a second however fast a game draws
 * them. OBS's game capture takes frames from the game itself, as it
 * presents them, and anti-cheat software that objects to most things that
 * reach into a game makes an exception for it. So the frames exist, inside
 * OBS, at the game's own rate; this carries them the rest of the way.
 *
 * In use: put the DLL where OBS looks for plugins that are not its own,
 * %ProgramData%\obs-studio\plugins\obs-beemu\bin\64bit, set OBS's frame rate
 * (Settings, Video) to the monitor's, and make a scene with a Game Capture
 * over a Display Capture, so that the desktop shows when no game is up.
 * The output starts with OBS. "Send to beemu window" in the Tools menu
 * stops and starts it: OBS will not change its video settings while any
 * output is running, this one included.
 */
#include <obs-module.h>
#include <obs-frontend-api.h>
#include <util/platform.h>

#include <windows.h>

#include "../beemufb/beemufb.h"

OBS_DECLARE_MODULE()

/*
 * The pointer, sent beside the frames.
 *
 * What OBS composes is a capture of the screen, and a capture has the
 * pointer in it only if the thing capturing put it there. The display
 * capture that works on this machine does not, whatever its box says. It
 * was drawn into the frames here for a while, and that put it where it
 * belonged and several frames late: a frame is captured, composed and read
 * back before it gets this far, and a pointer that trails the hand by that
 * much feels stuck. So the pointer is asked for directly — where it is,
 * what it looks like, whether it is showing — a thousand times a second on
 * a thread of its own, and handed over beside the frames for the window to
 * draw on whatever frame it has. A game that hides the pointer while it is
 * played hides it here too, since it is the same question the game
 * answered.
 *
 * A pointer's picture is not just colours: some of it may be "whatever is
 * underneath, inverted", which is how the text caret stays visible on any
 * background. Drawing the picture once on black and once on white tells
 * the two apart, and both are sent: see beemufb.h.
 */
struct pointer {
	HCURSOR shape; /* the one the pictures below are of */
	int w, h;
	int hot_x, hot_y; /* which pixel of the picture is the pointer's tip */
	uint8_t *on_black; /* w * h * 4 bytes, blue green red and a spare */
	uint8_t *on_white;
};

/* Copying a 1080p frame took one thread five to six milliseconds in this
 * guest, and a frame at 240 a second lasts four: alone, the sender could
 * never keep up. Three more threads take a quarter of the frame each. They
 * are kept, not made per frame: a thread made 240 times a second costs
 * more than the copy it was made for. */
#define HANDS 3

struct hand {
	HANDLE thread;
	HANDLE go, done;
	struct bfb *fb;
	const uint8_t *src;
	uint32_t at, bytes;
	volatile LONG leave;
};

static DWORD WINAPI hand_work(void *data)
{
	struct hand *h = data;
	for (;;) {
		WaitForSingleObject(h->go, INFINITE);
		if (h->leave)
			return 0;
		bfb_write_at(h->fb, h->at, h->src, h->bytes);
		SetEvent(h->done);
	}
}

struct sender {
	obs_output_t *output;
	struct bfb *fb;
	uint32_t format;
	uint32_t width;
	uint32_t height;
	struct pointer pointer;
	HANDLE watcher;          /* the thread that follows the pointer */
	volatile LONG watching;  /* cleared to end it */
	const uint8_t *last_data; /* the frame last offered, to know a repeat */
	uint64_t tally_since;     /* when the counts below were last reported */
	uint32_t sent, repeats, late;
	uint64_t copy_ns;
	uint64_t frame_ns;                    /* how long a frame lasts */
	uint64_t least_age, least_age_before; /* see LATE_FRAMES */
	struct hand hands[HANDS]; /* the threads that share a frame's copy */
};

/* A frame offered this many frame times later than frames usually are is
 * not sent: there is a newer one queued behind it, and sending this one
 * first is what keeps the picture behind. "Usually" is measured, not
 * assumed: OBS hands a frame over two or three frame times after it was
 * drawn even when nothing is late, because it reads frames back from the
 * card a few behind. A fixed limit of three frames at 240 a second passed
 * over a third of perfectly good frames, and would have passed over every
 * frame at 60. */
#define LATE_FRAMES 2
#define TALLY_EVERY_NS 10000000000ull

/* Draw a pointer's picture on a plain background into `out`. */
static bool pointer_on(HCURSOR shape, int w, int h, COLORREF background, uint8_t *out)
{
	BITMAPINFO info = {0};
	info.bmiHeader.biSize = sizeof(info.bmiHeader);
	info.bmiHeader.biWidth = w;
	info.bmiHeader.biHeight = -h; /* top row first */
	info.bmiHeader.biPlanes = 1;
	info.bmiHeader.biBitCount = 32;
	void *bits = NULL;
	HDC dc = CreateCompatibleDC(NULL);
	HBITMAP dib = dc ? CreateDIBSection(dc, &info, DIB_RGB_COLORS, &bits, NULL, 0) : NULL;
	bool ok = false;
	if (dib) {
		HGDIOBJ old = SelectObject(dc, dib);
		RECT all = {0, 0, w, h};
		HBRUSH brush = CreateSolidBrush(background);
		FillRect(dc, &all, brush);
		DeleteObject(brush);
		ok = DrawIconEx(dc, 0, 0, shape, 0, 0, 0, NULL, DI_NORMAL);
		GdiFlush();
		if (ok)
			memcpy(out, bits, (size_t)w * h * 4);
		SelectObject(dc, old);
		DeleteObject(dib);
	}
	if (dc)
		DeleteDC(dc);
	return ok;
}

/* Make the pictures of a pointer. */
static bool pointer_learn(struct pointer *p, HCURSOR shape)
{
	ICONINFO icon;
	if (!GetIconInfo(shape, &icon))
		return false;
	/* The size is the colour picture's, or half the mask's height when
	 * there is only a mask: such a pointer keeps its two masks one above
	 * the other. */
	BITMAP bm = {0};
	int w = 0, h = 0;
	if (icon.hbmColor && GetObject(icon.hbmColor, sizeof(bm), &bm)) {
		w = bm.bmWidth;
		h = bm.bmHeight;
	} else if (icon.hbmMask && GetObject(icon.hbmMask, sizeof(bm), &bm)) {
		w = bm.bmWidth;
		h = bm.bmHeight / 2;
	}
	if (icon.hbmColor)
		DeleteObject(icon.hbmColor);
	if (icon.hbmMask)
		DeleteObject(icon.hbmMask);
	if (w <= 0 || h <= 0 || w > 512 || h > 512)
		return false;

	bfree(p->on_black);
	bfree(p->on_white);
	p->on_black = bmalloc((size_t)w * h * 4);
	p->on_white = bmalloc((size_t)w * h * 4);
	p->w = w;
	p->h = h;
	p->hot_x = (int)icon.xHotspot;
	p->hot_y = (int)icon.yHotspot;
	p->shape = shape;
	if (!pointer_on(shape, w, h, RGB(0, 0, 0), p->on_black) ||
	    !pointer_on(shape, w, h, RGB(255, 255, 255), p->on_white)) {
		bfree(p->on_black);
		bfree(p->on_white);
		p->on_black = p->on_white = NULL;
		return false;
	}
	return true;
}

/* Follow the pointer until told to stop, saying where it is each
 * millisecond and what it looks like whenever that changes. */
static DWORD WINAPI pointer_watch(void *data)
{
	struct sender *s = data;
	struct pointer *p = &s->pointer;
	bool sent = false; /* whether the reader has this picture */
	/* Sleep(1) is a sixty-fourth of a second unless the clock is asked
	 * for better, and a pointer told of that seldom is the stuck one
	 * again. */
	timeBeginPeriod(1);
	while (s->watching) {
		CURSORINFO now = {0};
		now.cbSize = sizeof(now);
		bool showing = GetCursorInfo(&now) && (now.flags & CURSOR_SHOWING) && now.hCursor;
		if (showing && (now.hCursor != p->shape || !sent)) {
			sent = pointer_learn(p, now.hCursor);
			if (sent)
				bfb_shape(s->fb, (uint32_t)p->w, (uint32_t)p->h, p->hot_x, p->hot_y,
					  p->on_black, p->on_white);
		}
		/* The frame is the screen, or the screen scaled to it. */
		int sw = GetSystemMetrics(SM_CXSCREEN), sh = GetSystemMetrics(SM_CYSCREEN);
		if (showing && sent && sw > 0 && sh > 0)
			bfb_pointer(s->fb, (int32_t)((int64_t)now.ptScreenPos.x * s->width / sw),
				    (int32_t)((int64_t)now.ptScreenPos.y * s->height / sh), 1);
		else
			bfb_pointer(s->fb, 0, 0, 0);
		Sleep(1);
	}
	timeEndPeriod(1);
	return 0;
}

/* End the thread that follows the pointer, before its region goes. */
static void pointer_unwatch(struct sender *s)
{
	if (!s->watcher)
		return;
	InterlockedExchange(&s->watching, 0);
	WaitForSingleObject(s->watcher, INFINITE);
	CloseHandle(s->watcher);
	s->watcher = NULL;
}

static void hands_start(struct sender *s)
{
	for (int i = 0; i < HANDS; i++) {
		struct hand *h = &s->hands[i];
		if (h->thread)
			continue;
		h->leave = 0;
		h->go = CreateEvent(NULL, FALSE, FALSE, NULL);
		h->done = CreateEvent(NULL, FALSE, FALSE, NULL);
		h->thread = h->go && h->done ? CreateThread(NULL, 0, hand_work, h, 0, NULL) : NULL;
	}
}

static void hands_stop(struct sender *s)
{
	for (int i = 0; i < HANDS; i++) {
		struct hand *h = &s->hands[i];
		if (h->thread) {
			InterlockedExchange(&h->leave, 1);
			SetEvent(h->go);
			WaitForSingleObject(h->thread, INFINITE);
			CloseHandle(h->thread);
		}
		if (h->go)
			CloseHandle(h->go);
		if (h->done)
			CloseHandle(h->done);
		memset(h, 0, sizeof(*h));
	}
}

/* One plane with no padding, a share to each hand and one to the caller.
 * False if a hand is missing, and then nothing was written. */
static bool shared(struct sender *s, const uint8_t *plane)
{
	for (int i = 0; i < HANDS; i++)
		if (!s->hands[i].thread)
			return false;
	uint32_t parts = HANDS + 1;
	for (uint32_t i = 0; i < HANDS; i++) {
		struct hand *h = &s->hands[i];
		h->fb = s->fb;
		h->at = bfb_share(s->fb, i + 1, parts);
		h->bytes = bfb_share(s->fb, i + 2, parts) - h->at;
		h->src = plane + h->at;
		SetEvent(h->go);
	}
	bfb_write_at(s->fb, 0, plane, bfb_share(s->fb, 1, parts));
	for (int i = 0; i < HANDS; i++)
		WaitForSingleObject(s->hands[i].done, INFINITE);
	bfb_wrote(s->fb, bfb_share(s->fb, parts, parts));
	return true;
}

static const char *sender_name(void *unused)
{
	(void)unused;
	return "beemu window";
}

static void *sender_create(obs_data_t *settings, obs_output_t *output)
{
	(void)settings;
	struct sender *s = bzalloc(sizeof(*s));
	s->output = output;
	return s;
}

static void sender_destroy(void *data)
{
	struct sender *s = data;
	pointer_unwatch(s);
	hands_stop(s);
	bfb_close(s->fb);
	bfree(s->pointer.on_black);
	bfree(s->pointer.on_white);
	bfree(s);
}

static bool sender_start(void *data)
{
	struct sender *s = data;
	video_t *video = obs_output_video(s->output);
	if (!video)
		return false;
	s->width = video_output_get_width(video);
	s->height = video_output_get_height(video);
	s->frame_ns = video_output_get_frame_time(video);
	s->least_age = s->least_age_before = UINT64_MAX;
	s->tally_since = 0;
	s->last_data = NULL;

	/* Whatever OBS composes in is taken as it is where the window can
	 * draw it, which is every layout OBS offers by default. Converting
	 * here would be done on the processor, for every pixel of every
	 * frame, and the point of all this is frames. */
	switch (video_output_get_format(video)) {
	case VIDEO_FORMAT_NV12:
		s->format = BFB_NV12;
		break;
	case VIDEO_FORMAT_I420:
		s->format = BFB_I420;
		break;
	case VIDEO_FORMAT_BGRA:
	case VIDEO_FORMAT_BGRX:
		s->format = BFB_BGRX;
		break;
	default: {
		struct video_scale_info to = {0};
		to.format = VIDEO_FORMAT_NV12;
		to.width = s->width;
		to.height = s->height;
		obs_output_set_video_conversion(s->output, &to);
		s->format = BFB_NV12;
		blog(LOG_WARNING, "[beemu] OBS's colour format is converted to NV12 "
				  "for every frame; NV12 in Settings, Advanced avoids that");
	}
	}

	pointer_unwatch(s);
	bfb_close(s->fb);
	s->fb = bfb_open(s->format, s->width, s->height);
	if (!s->fb) {
		blog(LOG_ERROR, "[beemu] no memory for %ux%u frames", s->width, s->height);
		return false;
	}
	s->pointer.shape = NULL;
	s->watching = 1;
	s->watcher = CreateThread(NULL, 0, pointer_watch, s, 0, NULL);
	hands_start(s);
	if (!obs_output_can_begin_data_capture(s->output, 0))
		return false;
	blog(LOG_INFO, "[beemu] sending %ux%u frames", s->width, s->height);
	return obs_output_begin_data_capture(s->output, 0);
}

static void sender_stop(void *data, uint64_t ts)
{
	(void)ts;
	struct sender *s = data;
	obs_output_end_data_capture(s->output);
	pointer_unwatch(s);
	hands_stop(s);
	/* Closing wipes the region's tags, which is how the window learns
	 * at once that the frames have ended. */
	bfb_close(s->fb);
	s->fb = NULL;
}

/* A plane's rows, without whatever padding follows each. */
static void rows(struct bfb *fb, const uint8_t *plane, uint32_t stride, uint32_t bytes, uint32_t count)
{
	if (stride == bytes) {
		bfb_write(fb, plane, (size_t)bytes * count);
		return;
	}
	for (uint32_t y = 0; y < count; y++)
		bfb_write(fb, plane + (size_t)y * stride, bytes);
}

static void sender_raw_video(void *data, struct video_data *frame)
{
	struct sender *s = data;
	if (!s->fb)
		return;
	uint32_t w = s->width, h = s->height;
	uint32_t cw = (w + 1) / 2, ch = (h + 1) / 2;

	/* OBS keeps time for a receiver that is late by offering it the same
	 * frame again, once for every slot it missed, and holds newer frames
	 * back in a queue of sixteen meanwhile. Copying eight megabytes for
	 * each repeat made every late frame cause more late frames: after
	 * the first hiccup the queue never emptied, and what reached the
	 * window was a picture that changed once a second or less while the
	 * frame count said 240. From outside it looked like clicks and keys
	 * taking a second to do anything. So a repeat costs nothing here, and
	 * a frame already too old to be worth showing is passed over to reach
	 * the newer ones behind it. */
	uint64_t now = os_gettime_ns();
	bool repeat = frame->data[0] == s->last_data;
	uint64_t age = now > frame->timestamp ? now - frame->timestamp : 0;
	/* The usual age is the least seen lately: of this ten seconds and
	 * the ten before, so one window's start does not forget it. */
	if (!repeat && age < s->least_age)
		s->least_age = age;
	uint64_t usual = s->least_age < s->least_age_before ? s->least_age : s->least_age_before;
	bool late = !repeat && usual != UINT64_MAX && age > usual + LATE_FRAMES * s->frame_ns;
	s->last_data = frame->data[0];
	if (repeat)
		s->repeats++;
	else if (late)
		s->late++;
	if (now - s->tally_since > TALLY_EVERY_NS) {
		if (s->tally_since && (s->repeats || s->late))
			blog(LOG_INFO, "[beemu] in %.0f s: %u frames sent, %u repeats and %u late ones passed over, "
				       "%.2f ms to send one, frames usually %.1f ms old",
			     (double)(now - s->tally_since) / 1e9, s->sent, s->repeats, s->late,
			     s->sent ? (double)s->copy_ns / 1e6 / s->sent : 0.0, (double)usual / 1e6);
		s->least_age_before = s->least_age;
		s->least_age = UINT64_MAX;
		s->tally_since = now;
		s->sent = s->repeats = s->late = 0;
		s->copy_ns = 0;
	}
	if (repeat || late)
		return;

	bfb_begin(s->fb);
	switch (s->format) {
	case BFB_BGRX:
		if (frame->linesize[0] != w * 4 || !shared(s, frame->data[0]))
			rows(s->fb, frame->data[0], frame->linesize[0], w * 4, h);
		break;
	case BFB_NV12:
		rows(s->fb, frame->data[0], frame->linesize[0], w, h);
		rows(s->fb, frame->data[1], frame->linesize[1], cw * 2, ch);
		break;
	case BFB_I420:
		rows(s->fb, frame->data[0], frame->linesize[0], w, h);
		rows(s->fb, frame->data[1], frame->linesize[1], cw, ch);
		rows(s->fb, frame->data[2], frame->linesize[2], cw, ch);
		break;
	}
	bfb_end(s->fb);
	s->sent++;
	s->copy_ns += os_gettime_ns() - now;
}

static struct obs_output_info sender_info = {
	.id = "beemu_window_output",
	.flags = OBS_OUTPUT_VIDEO,
	.get_name = sender_name,
	.create = sender_create,
	.destroy = sender_destroy,
	.start = sender_start,
	.stop = sender_stop,
	.raw_video = sender_raw_video,
};

/* The one output, made when OBS has finished loading. */
static obs_output_t *sender;

static void toggle(void *unused)
{
	(void)unused;
	if (!sender)
		return;
	if (obs_output_active(sender))
		obs_output_stop(sender);
	else
		obs_output_start(sender);
}

static void on_event(enum obs_frontend_event event, void *unused)
{
	(void)unused;
	switch (event) {
	case OBS_FRONTEND_EVENT_FINISHED_LOADING:
		if (!sender)
			sender = obs_output_create("beemu_window_output", "beemu window", NULL, NULL);
		if (sender)
			obs_output_start(sender);
		break;
	case OBS_FRONTEND_EVENT_EXIT:
		if (sender) {
			obs_output_stop(sender);
			obs_output_release(sender);
			sender = NULL;
		}
		break;
	default:
		break;
	}
}

bool obs_module_load(void)
{
	obs_register_output(&sender_info);
	obs_frontend_add_event_callback(on_event, NULL);
	obs_frontend_add_tools_menu_item("Send to beemu window", toggle, NULL);
	return true;
}

const char *obs_module_description(void)
{
	return "Hands OBS's frames to beemu's window through guest memory";
}
