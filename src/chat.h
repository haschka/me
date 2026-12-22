/* The chat renderer and the reply parser for NemoChonk (Mistral tokenizer v15).

   The renderer is the checkpoint's own Jinja template (tokenizer.chat_template, "Mirrors
   mistral_common (tokenizer v15) InstructTokenizerV15 + InstructRequestNormalizerV15"),
   written out in C and held to the template byte for byte by tools/check_template.py:

     - bos, then every message in order; a system message anywhere is its own block;
     - before the first user turn: the tool list (each tool as
       {"type": "function", "function": {"name", "description", "parameters"}} through
       json.dumps, ", " between tools) and the model settings, {"reasoning_effort": ...}
       with the json schema of response_format first when there is one;
     - consecutive messages of one role are one turn, their texts joined by a blank line;
       a user turn whose single image comes last has it moved to the front of the turn;
     - an assistant turn: its reasoning in the reasoning block, its text (trailing spaces
       stripped when the turn carries no reasoning), then its tool calls as
       calls-marker name args-marker arguments, and eos;
     - tool results in the order of the calls that asked for them, then the rest.

   reasoning_effort is low, high (default) or max; the other words clients send are read
   as the nearest of those. Control tokens are never spelled in this file or in chat.c:
   they are taken from the vocabulary by id.

   The reply parser turns the model's tokens into content, reasoning and tool-call
   events. Only control tokens change its state, so nothing the model writes as text can
   open a reasoning block or a call. */
#ifndef ME_CHAT_H
#define ME_CHAT_H

#include "http.h"
#include "json.h"
#include "me.h"

#include <stddef.h>

/* Images one request may carry. A coding agent sends its whole history every turn,
 * screenshots included, so past this count the oldest ones are left out - the one the
 * user is asking about is the newest. They are left out ME_CHAT_IMAGE_DROP_STEP at a
 * time rather than one by one: dropping the oldest image changes the prompt where that
 * image stood, near its start, and every token after it has to be read again. One at a
 * time, that is every image turn of a long session re-reading the whole of it; in steps,
 * the front stays put for the next step's worth of images. */
#define ME_CHAT_MAX_IMAGES 32
#define ME_CHAT_IMAGE_DROP_STEP (ME_CHAT_MAX_IMAGES / 2)
#define ME_CHAT_MIME_MAX 64
#define ME_CHAT_MAX_IMAGE_BYTES (32u << 20)
/* What the transcript says where an image was when it cannot be shown. A bare
 * "[image 1: image/png, 253154 bytes]" was read by the model as an image it had been
 * shown: it answered a view of a PNG with "Now I can see the pattern much better!" and
 * described what it imagined. So the placeholder says what the model can and cannot
 * know, and why, in words it can hand to the user - the model is the only channel to
 * the user there is, because refusing the request instead would fail every later turn
 * of a conversation whose client resends its history. Two reasons, two sentences:
 * there is no tower, or there is one and the server runs batched (an encode needs the
 * whole thread pool, which the batched lane's driver shares). */
#define ME_CHAT_IMAGE_NOTE                                                                   \
    "The image content is not visible to you: this server was started without a vision "  \
    "encoder (--mmproj). Do not describe or guess what it shows; tell the user you cannot " \
    "see it, or inspect the file with other tools"
#define ME_CHAT_IMAGE_NOTE_BATCH                                                             \
    "The image content is not visible to you: this server runs several conversations at "  \
    "once (--batch) and shows images only when started with --batch 1. Do not describe or " \
    "guess what it shows; tell the user so, or inspect the file with other tools"

/* Vocabulary ids of the control tokens this model was trained with, as the
 * checkpoint's token_type array marks them. Kept as numbers so that no literal
 * marker sequence exists anywhere in this repository, including in its source. */
/* Mistral v15's control tokens, by id (tokenizer v15 / tekken: the first thousand ids
 * are control tokens). me_chat_supported checks every one of them is a control token in
 * the file and that bos and eos are the file's own. */
enum {
    ME_MARK_BOS = 1,
    ME_MARK_TURN_CLOSE = 2,     /* eos: the end of an assistant turn */
    ME_MARK_INST_OPEN = 3,
    ME_MARK_INST_CLOSE = 4,
    ME_MARK_TOOLS_OPEN = 5,
    ME_MARK_TOOLS_CLOSE = 6,
    ME_MARK_RESULTS_OPEN = 7,
    ME_MARK_RESULTS_CLOSE = 8,
    ME_MARK_CALLS = 9,
    ME_MARK_IMAGE_PAD = 10,     /* an image's place, expanded to its rows by the engine */
    ME_MARK_IMAGE_BREAK = 12,
    ME_MARK_IMAGE_END = 13,
    ME_MARK_SYS_OPEN = 17,
    ME_MARK_SYS_CLOSE = 18,
    ME_MARK_ARGS = 32,
    ME_MARK_CALL_ID = 33,
    ME_MARK_REASON_OPEN = 34,
    ME_MARK_REASON_CLOSE = 35,
    ME_MARK_SETTINGS_OPEN = 36,
    ME_MARK_SETTINGS_CLOSE = 37
};

/* One rendered request: the prompt bytes, plus what could not be represented as
 * text. `prompt` is already the prompt - the control tokens are inline in it,
 * and the tokenizer folds each one back to a single id. */
typedef struct {
    me_str prompt;
    me_image images[ME_CHAT_MAX_IMAGES];
    char *image_buf[ME_CHAT_MAX_IMAGES];
    char image_mime[ME_CHAT_MAX_IMAGES][ME_CHAT_MIME_MAX];
    int n_images;
    size_t image_bytes;
    int truncated_images; /* more images than ME_CHAT_MAX_IMAGES */
    int image_skip;       /* how many of the oldest images are left out */
    int image_seen;       /* image parts met so far, kept or not */
    int chat;             /* messages were rendered, as opposed to a raw prompt */
    int has_reasoning;   /* the transcript carries the model's own reasoning */
    int opens_reasoning; /* the prompt leaves the model inside an open reasoning block,
                            which is the only thing that decides where its next
                            tokens belong */
    int tools_rendered;   /* the schema preamble went in */
    long n_messages;
    /* Images go in as the template's three markers rather than as a sentence about
     * them: set when the caller said the engine can see (me_chat_opts.vision) and the
     * vocabulary has the markers. `image_mark` is their text, from the vocabulary. */
    int vision;
    char image_mark[160];
    const char *image_note; /* the sentence an unseen image gets */
} me_chat;

/* What the caller asked for, after the request's own spellings are reconciled.
 * A client can ask for thinking through enable_thinking, through a thinking
 * object, or by leaving reasoning_effort alone, so serve.c resolves all of them
 * into this and the renderer sees one decision. */
/* The template's four efforts. 0 is "not set": the renderer then reads the effort out
 * of enable_thinking and the two flags below, which is what callers that predate the
 * field write. */
enum { ME_EFFORT_UNSET = 0, ME_EFFORT_OFF, ME_EFFORT_LOW, ME_EFFORT_HIGH, ME_EFFORT_XHIGH };

typedef struct {
    int effort;           /* ME_EFFORT_*; me_chat_opts_from_body always sets it */
    int enable_thinking;  /* 0 = explicitly off, anything else = on */
    int effort_xhigh;     /* 1 = the xhigh sentence, 0 = the low one */
    int effort_low;
    int preserve_thinking; /* 1 unless the caller set it false */
    /* Not a client knob. Set by the server from --empty-thinking-blocks: a replayed
     * assistant turn that carried no reasoning text renders an empty reasoning
     * block only when this is on. An empty block is not neutral, it is the shape
     * the model reads as "thought of nothing", and a client that never sends
     * thinking back would otherwise replay forty turns of an assistant that never
     * thinks. */
    int empty_thinking_blocks;
    /* Not a client knob either: the server sets it when the engine has a vision tower
     * that will turn each image's position into the image's rows. Off, an image is a
     * sentence that says it cannot be seen. */
    int vision;
    /* Set with vision off when the engine has a tower and the server runs batched, so
     * the note says that rather than that there is no tower. */
    int vision_batched;
} me_chat_opts;

/* The effort the renderer will name: "off", "low", "high" or "xhigh". */
const char *me_chat_effort_name(const me_chat_opts *o);

/* Fills o from a request body: enable_thinking (also accepted inside
 * chat_template_kwargs and any other top-level object a client invents),
 * reasoning_effort, preserve_thinking, and the thinking-object shape. Unknown
 * efforts are reported as an error, which is what the template does. */
int me_chat_opts_from_body(const me_json *body, me_chat_opts *o, char *why, size_t whyn);

/* Does this vocabulary have this model's control tokens where the model expects
 * them? 0 means the renderer must not be used; serve.c then flattens messages
 * the plain way, as it always did for a checkpoint it cannot speak to. */
int me_chat_supported(const me_tok *t);

/* Renders messages[] (and tools[]) into r. why is filled on failure. */
int me_chat_render(me_tok *t, const me_json *body, const me_chat_opts *o, me_chat *r, char *why,
                   size_t whyn);
void me_chat_free(me_chat *r);

/* A message's role, with the OpenAI default of user when it is missing. */
const char *me_chat_role(const me_json *m);

/* Decodes one base64 data URL into the next slot of r, recording its mime type
 * and size so a caller can report what it was handed. Fills why on failure,
 * including the refusal to fetch an http(s) URL. */
int me_chat_record_image(me_chat *r, const char *url, char *why, size_t whyn);

/* --------------------------------------------------------------- turn parser
 *
 * Splits the decoded stream into the three things a reply can contain. Only the
 * control tokens decide state, which is why the parser is driven token by token
 * with its id: the reasoning block, the answer, and a request to call a tool
 * are all delimited by ids, and nothing a model writes inside the answer can be
 * mistaken for one of them.
 *
 * A tool call is opened as soon as its function's name is whole, so a client can
 * draw it while the model is still writing it - a file write is minutes of
 * arguments. Its argument object then grows in pieces (ME_TURN_CALL_ARGS_PART) as
 * the model writes it: a string parameter's value as it arrives, any other value
 * once its parameter closes, because only then is it known what it is. When the
 * block closes, ME_TURN_CALL_ARGS repeats the whole object; the pieces are always
 * exactly its prefix, so a client may use either. A call that was opened and
 * never closed makes the turn's finish "length", because a client that was told a
 * call exists runs it on any other finish, with whatever arguments it has. */
enum {
    ME_TURN_CONTENT,   /* answer text */
    ME_TURN_REASONING, /* reasoning text */
    ME_TURN_CALL_OPEN, /* a tool request started; index, name, id are set */
    ME_TURN_CALL_ARGS, /* the request's arguments as one JSON object string */
    ME_TURN_CALL_CLOSE,
    ME_TURN_STOP, /* the assistant turn ended */
    /* A request block closed with nothing in it that reads as a call, and was dropped.
     * `utf8`/`nbytes` are its text. Reported so the server can say so: a dropped block
     * reaches a client as the text before it and a plain stop - a turn that looks like
     * the model simply ended it. */
    ME_TURN_CALL_DROPPED,
    /* The next bytes of the open request's argument object, in order; see above. */
    ME_TURN_CALL_ARGS_PART
};

typedef struct {
    int kind;
    const char *utf8;
    int nbytes;
    int index;          /* tool request number, from 0 */
    const char *name;   /* tool name, ME_TURN_CALL_OPEN */
    int name_len;
    const char *call_id; /* synthesised id, stable for one request */
    const char *finish;  /* ME_TURN_STOP: stop or tool_calls */
} me_turn_ev;

typedef int (*me_turn_cb)(void *user, const me_turn_ev *ev);

typedef struct me_turn me_turn;

/* starts_in_reasoning: 1 when the prompt left the model inside a reasoning
 * block, which is the normal case, 0 when thinking was turned off. */
me_turn *me_turn_new(me_turn_cb cb, void *user, int starts_in_reasoning);
void me_turn_free(me_turn *t);

/* The stem that a reply's tool-call ids are built from, normally the id of the
 * request being answered. A client keys its own tool-call state by id: the block
 * of interface a call is drawn into, and the table a result is folded back into
 * the call it belongs to, are both found by that id. So an id handed out twice in
 * one conversation costs two things at once - the second call never gets a block
 * of its own, because the client finds the first one and writes over it, and the
 * results of both collapse into whichever one the id maps to last. Numbering calls
 * from 0, which is what happens with no stem set, is unique inside a reply and
 * nothing wider, and a reply is one turn of a conversation that keeps going. */
void me_turn_set_id_prefix(me_turn *t, const char *prefix);

/* The request's tools[] array, which decides what a parameter's value is. The model
 * writes every value as bare text between two tags, and the argument object a client
 * receives is JSON, so something has to say whether `001` is a number or a string.
 * The schema says so: a parameter declared "string" is the text the model wrote, byte
 * for byte inside the newline that frames it - indentation and quotes included, which
 * is what an edit tool's old_string has to be to match anything. Anything else is
 * read as JSON and re-serialised, so what leaves is always valid JSON. A parameter the
 * schema does not mention falls back to reading the text. charmbracelet's client names
 * background shells "001", "00A", and a guess that wrote 001 as a number made every
 * job_output call arrive as invalid JSON, which the client then replaced with {}.
 * The pointer is borrowed and has to outlive the parser; NULL means no schema. */
void me_turn_set_tools(me_turn *t, const me_json *tools);

/* One decoded token. `utf8` is its text and must be empty for a control token,
 * which is what the engine reports. Non-zero stops generation (a client that
 * went away). Malformed structure is skipped, never forwarded as answer text.
 *
 * One rescue happens at the turn close. A turn that closes while its reasoning block
 * is still open, having written no answer and asked for nothing, wrote its answer
 * inside the reasoning: the reasoning text is then reported once more as answer text,
 * just before the stop. Without it the reply holds nothing a client shows, and a
 * sub-agent whose last turn is that shape hands its parent "produced no text output"
 * after minutes of work. A turn cut off by the budget is not rescued - it did not
 * choose to end, and finish_reason length already says so. */
int me_turn_token(me_turn *t, int id, const char *utf8, int nbytes);
/* Flushes what is pending at the end of generation: text held back inside an
 * unterminated block is dropped, because a reply cut off mid-request is
 * suppressed by the client anyway. */
int me_turn_end(me_turn *t);
long me_turn_reasoning_bytes(const me_turn *t);
/* A call was opened to the client and its block never closed. The reply's finish has
 * to say "length" then, whatever else ended it. */
int me_turn_aborted(const me_turn *t);

#endif /* ME_CHAT_H */
