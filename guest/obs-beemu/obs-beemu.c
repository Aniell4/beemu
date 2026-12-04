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

#include "../beemufb/beemufb.h"

OBS_DECLARE_MODULE()

struct sender {
	obs_output_t *output;
	struct bfb *fb;
	uint32_t format;
	uint32_t width;
	uint32_t height;
};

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
	bfb_close(s->fb);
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

	bfb_close(s->fb);
	s->fb = bfb_open(s->format, s->width, s->height);
	if (!s->fb) {
		blog(LOG_ERROR, "[beemu] no memory for %ux%u frames", s->width, s->height);
		return false;
	}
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

	bfb_begin(s->fb);
	switch (s->format) {
	case BFB_BGRX:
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
