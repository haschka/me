/* See chat.h: the v15 template, written out, and the reply parser. Each block cites the
 * template construct it reproduces. Control tokens come from the vocabulary by id. */
#define _GNU_SOURCE
#include "chat.h"

#include "http.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#pragma GCC diagnostic ignored "-Wunused-function"

#define MARK_MAX 48
#define MARK_N 38

typedef struct {
    char t[MARK_N][MARK_MAX]; /* the text of control token i, for the ids this file uses */
} marks;

static void putc1(me_str *o, char c) { me_str_append(o, &c, 1); }

static int mark_text(const me_tok *t, int id, char *out, size_t n) {
    if (!t || !me_tok_is_special(t, id))
        return -1;
    long got = me_tok_decode(t, &id, 1, out, n);
    return got <= 0 ? -1 : 0;
}

static const int MARK_IDS[] = {
    ME_MARK_BOS, ME_MARK_TURN_CLOSE, ME_MARK_INST_OPEN, ME_MARK_INST_CLOSE, ME_MARK_TOOLS_OPEN,
    ME_MARK_TOOLS_CLOSE, ME_MARK_RESULTS_OPEN, ME_MARK_RESULTS_CLOSE, ME_MARK_CALLS,
    ME_MARK_IMAGE_PAD, ME_MARK_IMAGE_BREAK, ME_MARK_IMAGE_END, ME_MARK_SYS_OPEN,
    ME_MARK_SYS_CLOSE, ME_MARK_ARGS, ME_MARK_CALL_ID, ME_MARK_REASON_OPEN,
    ME_MARK_REASON_CLOSE, ME_MARK_SETTINGS_OPEN, ME_MARK_SETTINGS_CLOSE};

static int marks_load(const me_tok *t, marks *m) {
    memset(m, 0, sizeof *m);
    for (size_t i = 0; i < sizeof MARK_IDS / sizeof MARK_IDS[0]; i++)
        if (mark_text(t, MARK_IDS[i], m->t[MARK_IDS[i]], MARK_MAX))
            return -1;
    return 0;
}

int me_chat_supported(const me_tok *t) {
    marks m;
    if (!t || me_tok_n_vocab(t) < 1000)
        return 0;
    if (me_tok_eos(t) != ME_MARK_TURN_CLOSE || me_tok_bos(t) != ME_MARK_BOS)
        return 0;
    return marks_load(t, &m) == 0;
}

/* --------------------------------------------------------------- small bits */

typedef struct {
    const char *p;
    size_t n;
} slice;

/* Jinja's trim filter: whitespace off both ends, the bytes in between kept. */
static slice trim_slice(const char *p, size_t n) {
    slice s = { p ? p : "", n };
    while (s.n && isspace((unsigned char)s.p[0])) {
        s.p++;
        s.n--;
    }
    while (s.n && isspace((unsigned char)s.p[s.n - 1]))
        s.n--;
    return s;
}

static void put_slice(me_str *o, slice s) { me_str_append(o, s.p, s.n); }

/* Plain-text tags, from character codes. The model sees the tag bytes; whether
 * one of them is also a control token is the tokenizer's decision, and folding
 * it to a single id is what the training renderer's output did as well. */
static void put_tag(me_str *o, const char *name, int closing) {
    char t[96];
    snprintf(t, sizeof t, "%c%s%s%c", (char)60, closing ? "/" : "", name, (char)62);
    me_str_puts(o, t);
}

static void put_tag_value(me_str *o, const char *name, const char *val) {
    char t[512];
    snprintf(t, sizeof t, "%c%s=%s%c", (char)60, name, val ? val : "", (char)62);
    me_str_puts(o, t);
}

/* ------------------------------------------------- JSON a client is handed
 *
 * The argument object of a tool request, as it leaves for the client: ASCII only, with
 * < > & ' escaped as well, which is valid JSON any parser takes and safe in any
 * transport. It is not what the prompt uses - the model was trained on Python's
 * json.dumps, which py_jvalue below reproduces - and the two were once one function,
 * which put a schema block in every prompt that the model had never seen. */

/* The inside of a JSON string, without its quotes. A value reported in pieces is
 * escaped piece by piece, and esc_cut is what makes that the same bytes as one
 * piece would have been. */
static void put_jesc(me_str *o, const char *p, size_t n) {
    for (size_t i = 0; i < n; i++) {
        unsigned char c = (unsigned char)p[i];
        const char *e = NULL;
        switch (c) {
        case '"': e = "\\\""; break;
        case '\\': e = "\\\\"; break;
        case '\n': e = "\\n"; break;
        case '\r': e = "\\r"; break;
        case '\t': e = "\\t"; break;
        case '\b': e = "\\b"; break;
        case '\f': e = "\\f"; break;
        default: break;
        }
        if (e) {
            me_str_puts(o, e);
            continue;
        }
        if (c == '<') { me_str_puts(o, "\\u003c"); continue; }
        if (c == '>') { me_str_puts(o, "\\u003e"); continue; }
        if (c == '&') { me_str_puts(o, "\\u0026"); continue; }
        if (c == '\'') { me_str_puts(o, "\\u0027"); continue; }
        if (c < 0x20 || c == 0x7f) {
            me_str_appendf(o, "\\u%04x", c);
            continue;
        }
        if (c < 0x80) {
            putc1(o, (char)c);
            continue;
        }
        /* ASCII-only output: a codepoint arrives as its escape sequence, and
         * above the plane boundary as the surrogate pair the filter emits. */
        unsigned cp = 0;
        int extra = 0;
        if (c < 0xe0) { cp = c & 0x1f; extra = 1; }
        else if (c < 0xf0) { cp = c & 0x0f; extra = 2; }
        else { cp = c & 0x07; extra = 3; }
        int ok = 1;
        for (int k = 1; k <= extra; k++) {
            if (i + (size_t)k >= n || ((unsigned char)p[i + k] & 0xc0) != 0x80) {
                ok = 0;
                break;
            }
            cp = (cp << 6) | ((unsigned char)p[i + k] & 0x3f);
        }
        if (!ok) {
            me_str_puts(o, "\\ufffd");
            continue;
        }
        i += (size_t)extra;
        if (cp < 0x10000) {
            me_str_appendf(o, "\\u%04x", cp);
        } else {
            unsigned hi = 0xd800 + ((cp - 0x10000) >> 10);
            unsigned lo = 0xdc00 + ((cp - 0x10000) & 0x3ff);
            me_str_appendf(o, "\\u%04x\\u%04x", hi, lo);
        }
    }
}

static void put_jstr(me_str *o, const char *p, size_t n) {
    putc1(o, '"');
    put_jesc(o, p, n);
    putc1(o, '"');
}

/* The longest prefix of p[from, to) that put_jesc reads in whole steps. A step is
 * one byte, or a lead byte with the continuation bytes it announces; a step that
 * could still be completed by bytes not yet written is left for the next piece. */
static size_t esc_cut(const char *p, size_t from, size_t to) {
    size_t i = from;
    while (i < to) {
        unsigned char c = (unsigned char)p[i];
        if (c < 0x80) {
            i++;
            continue;
        }
        int extra = c < 0xe0 ? 1 : c < 0xf0 ? 2 : 3;
        if (i + (size_t)extra >= to)
            break;
        int ok = 1;
        for (int k = 1; k <= extra; k++)
            if (((unsigned char)p[i + (size_t)k] & 0xc0) != 0x80) {
                ok = 0;
                break;
            }
        i += ok ? 1 + (size_t)extra : 1;
    }
    return i;
}

static void put_num(me_str *o, double d) {
    char t[40];
    if (d != d || d > 1e308 || d < -1e308) {
        me_str_puts(o, "null");
        return;
    }
    if (d == (double)(long long)d && d >= -1e15 && d <= 1e15) {
        snprintf(t, sizeof t, "%.0f", d);
    } else {
        for (int p = 1; p <= 17; p++) {
            snprintf(t, sizeof t, "%.*g", p, d);
            if (strtod(t, NULL) == d)
                break;
        }
    }
    me_str_puts(o, t);
}

/* ------------------------------------------- the tojson the model was trained with
 *
 * The template writes every tool, and every non-string argument of a replayed call, with
 * `tojson`. Which `tojson` decides the bytes, and the one that matters is the one the
 * training data was rendered with: transformers replaces Jinja's own filter with
 * json.dumps(x, ensure_ascii=False) - keys in the order they came, ", " and ": " between
 * them, non-ASCII and < > & ' as themselves - and llama.cpp's renderer does the same.
 * Jinja's stock filter (sorted keys, everything escaped, no spaces) is what put_jvalue
 * above reproduces, and it is a schema block the model never saw: every key moved,
 * every space gone, on the one part of every prompt that teaches it its tools. */

static void py_jstr(me_str *o, const char *p, size_t n) {
    putc1(o, '"');
    for (size_t i = 0; i < n; i++) {
        const unsigned char c = (unsigned char)p[i];
        switch (c) {
        case '"': me_str_puts(o, "\\\""); continue;
        case '\\': me_str_puts(o, "\\\\"); continue;
        case '\n': me_str_puts(o, "\\n"); continue;
        case '\r': me_str_puts(o, "\\r"); continue;
        case '\t': me_str_puts(o, "\\t"); continue;
        case '\b': me_str_puts(o, "\\b"); continue;
        case '\f': me_str_puts(o, "\\f"); continue;
        default: break;
        }
        if (c < 0x20)
            me_str_appendf(o, "\\u%04x", c);
        else
            putc1(o, (char)c);
    }
    putc1(o, '"');
}

/* Python's repr of a float, which is what json.dumps writes: the shortest digits that
 * read back as the same double, fixed between 1e-4 and 1e16 with a ".0" when the value
 * is whole, and an exponent of at least two digits outside that range. */
static void py_float(me_str *o, double d) {
    char t[40], m[40];
    if (d != d || d > 1.7976931348623157e308 || d < -1.7976931348623157e308) {
        me_str_puts(o, d != d ? "NaN" : d > 0 ? "Infinity" : "-Infinity");
        return;
    }
    int p = 1;
    for (; p <= 17; p++) {
        snprintf(t, sizeof t, "%.*e", p - 1, d);
        if (strtod(t, NULL) == d)
            break;
    }
    /* t is d.ddde±XX with p significant digits */
    const char *e = strchr(t, 'e');
    const int exp10 = atoi(e + 1);
    size_t nd = 0;
    const int neg = t[0] == '-';
    for (const char *q = t + neg; q < e; q++)
        if (*q != '.')
            m[nd++] = *q;
    m[nd] = 0;
    if (exp10 < -4 || exp10 >= 16) {
        me_str_appendf(o, "%s%c", neg ? "-" : "", m[0]);
        if (nd > 1)
            me_str_appendf(o, ".%s", m + 1);
        me_str_appendf(o, "e%c%02d", exp10 < 0 ? '-' : '+', exp10 < 0 ? -exp10 : exp10);
        return;
    }
    if (neg)
        putc1(o, '-');
    if (exp10 < 0) {
        me_str_puts(o, "0.");
        for (int k = 0; k < -exp10 - 1; k++)
            putc1(o, '0');
        me_str_puts(o, m);
        return;
    }
    for (int k = 0; k <= exp10; k++)
        putc1(o, k < (int)nd ? m[k] : '0');
    putc1(o, '.');
    if ((int)nd > exp10 + 1)
        me_str_puts(o, m + exp10 + 1);
    else
        putc1(o, '0');
}

/* A JSON number the way Python reads and writes it back: a literal without a fraction or
 * an exponent is an int and stays its digits; anything else is a float. */
static void py_num(me_str *o, const me_json *v) {
    const char *lit = v->str;
    if (lit && !strpbrk(lit, ".eE")) {
        const char *q = lit;
        int neg = 0;
        if (*q == '-') {
            neg = 1;
            q++;
        }
        while (q[0] == '0' && q[1])
            q++;
        if (neg && !(q[0] == '0' && !q[1]))
            putc1(o, '-');
        me_str_puts(o, q);
        return;
    }
    py_float(o, v->num);
}

static void py_jvalue(me_str *o, const me_json *v) {
    if (!v) {
        me_str_puts(o, "null");
        return;
    }
    switch (v->kind) {
    case ME_JSON_NULL: me_str_puts(o, "null"); break;
    case ME_JSON_BOOL: me_str_puts(o, v->boolean ? "true" : "false"); break;
    case ME_JSON_NUM: py_num(o, v); break;
    case ME_JSON_STR: py_jstr(o, v->str ? v->str : "", v->str_len); break;
    case ME_JSON_ARR:
        putc1(o, '[');
        for (const me_json *k = v->child; k; k = k->next) {
            if (k != v->child)
                me_str_puts(o, ", ");
            py_jvalue(o, k);
        }
        putc1(o, ']');
        break;
    case ME_JSON_OBJ:
        putc1(o, '{');
        for (const me_json *k = v->child; k; k = k->next) {
            if (k != v->child)
                me_str_puts(o, ", ");
            py_jstr(o, k->key ? k->key : "", k->key ? strlen(k->key) : 0);
            me_str_puts(o, ": ");
            py_jvalue(o, k);
        }
        putc1(o, '}');
        break;
    }
}

int me_chat_record_image(me_chat *r, const char *url, char *why, size_t whyn) {
    if (!r || !url)
        return -1;
    if (strncmp(url, "data:", 5)) {
        snprintf(why, whyn,
                 "image_url must be a base64 data: URL; this build does not fetch http(s) "
                 "image URLs");
        return -1;
    }
    const char *comma = strchr(url, ',');
    if (!comma) {
        snprintf(why, whyn, "malformed data URL (no comma)");
        return -1;
    }
    if (!strcasestr(url, ";base64")) {
        snprintf(why, whyn, "only ;base64 data URLs are supported");
        return -1;
    }
    const char *m = url + 5, *me = comma;
    const char *semi = memchr(url + 5, ';', (size_t)(comma - (url + 5)));
    if (semi)
        me = semi;
    snprintf(r->image_mime[r->n_images], ME_CHAT_MIME_MAX, "%.*s", (int)(me - m), m);
    if (!r->image_mime[r->n_images][0])
        snprintf(r->image_mime[r->n_images], ME_CHAT_MIME_MAX, "application/octet-stream");

    const char *data = comma + 1;
    size_t dlen = strlen(data);
    size_t cap = dlen / 4 * 3 + 4;
    if (cap > ME_CHAT_MAX_IMAGE_BYTES) {
        snprintf(why, whyn, "image over %d MiB", ME_CHAT_MAX_IMAGE_BYTES >> 20);
        return -1;
    }
    unsigned char *bytes = malloc(cap);
    if (!bytes) {
        snprintf(why, whyn, "out of memory decoding the image");
        return -1;
    }
    long n = me_b64_decode(data, dlen, bytes, cap);
    if (n < 0) {
        free(bytes);
        snprintf(why, whyn, "image is not valid base64");
        return -1;
    }
    r->image_buf[r->n_images] = (char *)bytes;
    r->images[r->n_images].bytes = bytes;
    r->images[r->n_images].len = (size_t)n;
    r->images[r->n_images].mime = r->image_mime[r->n_images];
    r->image_bytes += (size_t)n;
    r->n_images++;
    return 0;
}

/* ---------------------------------------------------------------- options */

static const char *const EFFORT_NAME[5] = {"high", "low", "low", "high", "max"};

static const me_json *lookup_any(const me_json *body, const char *key) {
    const me_json *v = me_json_at(body, key);
    if (v)
        return v;
    const me_json *kw = me_json_at(body, "chat_template_kwargs");
    return kw && kw->kind == ME_JSON_OBJ ? me_json_at(kw, key) : NULL;
}

static int truthy(const me_json *v, int dflt) {
    if (!v)
        return dflt;
    if (v->kind == ME_JSON_BOOL)
        return v->boolean;
    if (v->kind == ME_JSON_NUM)
        return v->num != 0;
    if (v->kind == ME_JSON_STR)
        return v->str && strcmp(v->str, "false") && strcmp(v->str, "0") && *v->str;
    return dflt;
}

static void set_effort(me_chat_opts *o, int e) {
    o->effort = e;
    o->effort_xhigh = e == ME_EFFORT_XHIGH;
    o->effort_low = e == ME_EFFORT_LOW || e == ME_EFFORT_OFF;
    o->enable_thinking = 1; /* the model decides how long it thinks; effort is the dial */
}

int me_chat_opts_from_body(const me_json *body, me_chat_opts *o, char *why, size_t whyn) {
    if (!body || !o)
        return -1;
    memset(o, 0, sizeof *o);
    set_effort(o, ME_EFFORT_HIGH); /* the template's default */
    o->preserve_thinking = 1;
    const me_json *eff = lookup_any(body, "reasoning_effort");
    if (eff && eff->kind == ME_JSON_STR && eff->str && *eff->str) {
        /* The template takes low, high and max; the other words clients send are read
         * as the nearest of those rather than refusing the turn. */
        const char *s = eff->str;
        if (!strcmp(s, "max") || !strcmp(s, "xhigh"))
            set_effort(o, ME_EFFORT_XHIGH);
        else if (!strcmp(s, "high") || !strcmp(s, "medium"))
            set_effort(o, ME_EFFORT_HIGH);
        else if (!strcmp(s, "low") || !strcmp(s, "minimal") || !strcmp(s, "none") || !strcmp(s, "off"))
            set_effort(o, ME_EFFORT_LOW);
        else {
            snprintf(why, whyn,
                     "reasoning_effort '%s' is not supported; this model takes low, high "
                     "(default) and max (minimal, none and off are read as low, medium as "
                     "high, xhigh as max)", s);
            return -1;
        }
    }
    /* "thinking off" in the other spellings: the least reasoning this model has */
    const me_json *th = lookup_any(body, "enable_thinking");
    const me_json *tk = me_json_at(body, "thinking");
    if ((th && !truthy(th, 1)) ||
        (tk && tk->kind == ME_JSON_OBJ &&
         ((me_json_at(tk, "enabled") && !truthy(me_json_at(tk, "enabled"), 1)) ||
          (me_json_str_at(tk, "type", NULL) && !strcmp(me_json_str_at(tk, "type", ""), "disabled")))))
        set_effort(o, ME_EFFORT_LOW);
    return 0;
}

const char *me_chat_effort_name(const me_chat_opts *o) {
    int e = o ? o->effort : ME_EFFORT_HIGH;
    if (e < 0 || e > 4)
        e = ME_EFFORT_HIGH;
    return EFFORT_NAME[e];
}

/* --------------------------------------------------------------- rendering */

static int is_system_role(const char *role) {
    return role && (!strcmp(role, "system") || !strcmp(role, "developer"));
}

const char *me_chat_role(const me_json *m) {
    const char *role = me_json_str_at(m, "role", NULL);
    if (!role)
        return "user";
    return is_system_role(role) ? "system" : role;
}

static const me_json **collect(const me_json *arr, size_t *n) {
    size_t count = me_json_len(arr);
    const me_json **v = malloc((count + 1) * sizeof *v);
    if (!v)
        return NULL;
    size_t i = 0;
    for (const me_json *k = arr->child; k; k = k->next)
        v[i++] = k;
    v[i] = NULL;
    *n = count;
    return v;
}

static int is_image_part(const char *type) {
    return !strcmp(type, "image_url") || !strcmp(type, "image") || !strcmp(type, "input_image");
}

static const char *part_type(const me_json *part) {
    const char *type = me_json_str_at(part, "type", "");
    if (!*type && me_json_str_at(part, "text", NULL))
        type = "text";
    return type;
}

static const char *msg_reasoning(const me_json *m) {
    const char *r = me_json_str_at(m, "reasoning_content", NULL);
    if (!r || !*r)
        r = me_json_str_at(m, "reasoning", NULL);
    return r && *r ? r : NULL;
}

typedef struct {
    int text;      /* the template's ns.text / state.text */
    int img_first; /* the run's single trailing image goes right after the open */
} cstate;

typedef struct {
    me_str *o;
    me_chat *r;
    const marks *mk;
    char *why;
    size_t whyn;
} rctx;

/* An image, recorded in the order it lands in the prompt, and its mark. */
static int put_image(rctx *c, const me_json *part, const char *role) {
    me_chat *r = c->r;
    if (strcmp(role, "user") && strcmp(role, "tool")) {
        snprintf(c->why, c->whyn, "Unsupported content for %s", role);
        return -1;
    }
    const me_json *iu = me_json_at(part, "image_url");
    const char *url = iu ? me_json_str_at(iu, "url", "") : NULL;
    if (iu && iu->kind == ME_JSON_STR)
        url = iu->str;
    if (!url)
        url = me_json_str_at(part, "image", NULL);
    if (!url || !*url) {
        snprintf(c->why, c->whyn, "image part has no url");
        return -1;
    }
    if (r->image_seen++ < r->image_skip || r->n_images >= ME_CHAT_MAX_IMAGES) {
        r->truncated_images = 1;
        me_str_puts(c->o, "[an earlier image, left out: this request carries more images than the server takes]");
        return 0;
    }
    if (me_chat_record_image(r, url, c->why, c->whyn))
        return -1;
    if (r->vision)
        me_str_puts(c->o, r->image_mark);
    else
        me_str_appendf(c->o, "[image %d: %s, %zu bytes. %s]", r->n_images,
                       r->image_mime[r->n_images - 1], r->images[r->n_images - 1].len,
                       r->image_note ? r->image_note : ME_CHAT_IMAGE_NOTE);
    return 0;
}

/* The template's content(message, state, strip) macro. */
static int put_content(rctx *c, const me_json *m, cstate *st, int strip) {
    const char *role = me_chat_role(m);
    const me_json *content = me_json_at(m, "content");
    const char *sep = st->text ? "\n\n" : "";
    if (!content || content->kind == ME_JSON_NULL)
        return 0;
    if (content->kind == ME_JSON_STR) {
        if (!content->str_len)
            return 0;
        me_str_puts(c->o, sep);
        size_t n = content->str_len;
        if (strip)
            while (n && content->str[n - 1] == ' ')
                n--;
        me_str_append(c->o, content->str, n);
        st->text = 1;
        return 0;
    }
    if (content->kind != ME_JSON_ARR) {
        snprintf(c->why, c->whyn, "message content must be a string or an array of parts");
        return -1;
    }
    if (!me_json_len(content))
        return 0;
    int last = -1, texts = 0;
    if (strip) {
        int k = 0;
        for (const me_json *p = content->child; p; p = p->next) {
            const char *tx = me_json_str_at(p, "text", NULL);
            if (!strcmp(part_type(p), "text") && tx && *tx)
                last = k++;
        }
    }
    for (const me_json *p = content->child; p; p = p->next) {
        const char *type = part_type(p);
        if (!strcmp(type, "text")) {
            const char *tx = me_json_str_at(p, "text", NULL);
            if (tx && *tx) {
                me_str_puts(c->o, sep);
                size_t n = strlen(tx);
                if (texts == last)
                    while (n && tx[n - 1] == ' ')
                        n--;
                me_str_append(c->o, tx, n);
                texts++;
                sep = "";
                st->text = 1;
            }
        } else if (is_image_part(type) && (!strcmp(role, "user") || !strcmp(role, "tool"))) {
            if (!st->img_first) {
                if (put_image(c, p, role))
                    return -1;
                sep = "";
                st->text = 0;
            }
        } else if (!strcmp(type, "thinking") && !strcmp(role, "assistant")) {
            const char *th = me_json_str_at(p, "thinking", "");
            me_str_puts(c->o, c->mk->t[ME_MARK_REASON_OPEN]);
            me_str_puts(c->o, th);
            sep = "";
            st->text = 0;
            const me_json *cl = me_json_at(p, "closed");
            if (!cl || truthy(cl, 1))
                me_str_puts(c->o, c->mk->t[ME_MARK_REASON_CLOSE]);
            c->r->has_reasoning = 1;
        } else {
            snprintf(c->why, c->whyn, "Unsupported content for %s", role);
            return -1;
        }
    }
    return 0;
}

/* tool arguments: a string as the client sent it, anything else through tojson */
static void put_args(me_str *o, const me_json *fn) {
    const me_json *a = fn ? me_json_at(fn, "arguments") : NULL;
    if (!a || a->kind == ME_JSON_NULL || (a->kind == ME_JSON_STR && !a->str_len) ||
        (a->kind == ME_JSON_OBJ && !a->child) || (a->kind == ME_JSON_BOOL && !a->boolean)) {
        me_str_puts(o, "{}");
        return;
    }
    if (a->kind == ME_JSON_STR)
        me_str_append(o, a->str, a->str_len);
    else
        py_jvalue(o, a);
}

int me_chat_render(me_tok *t, const me_json *body, const me_chat_opts *o, me_chat *r, char *why,
                   size_t whyn) {
    marks mk;
    if (!t || !body || !r || marks_load(t, &mk)) {
        snprintf(why, whyn, "this checkpoint's control tokens are not the ones v15 uses");
        return -1;
    }
    r->chat = 1;
    r->vision = o && o->vision;
    r->image_note = o && o->vision_batched ? ME_CHAT_IMAGE_NOTE_BATCH : ME_CHAT_IMAGE_NOTE;
    /* an image's place: the pad the engine expands into the tower's rows, then the end
     * mark llama.cpp's mtmd appends after a pixtral image */
    snprintf(r->image_mark, sizeof r->image_mark, "%s%s", mk.t[ME_MARK_IMAGE_PAD],
             mk.t[ME_MARK_IMAGE_END]);
    const me_json *msgs = me_json_at(body, "messages");
    if (!msgs || msgs->kind != ME_JSON_ARR || !me_json_len(msgs)) {
        snprintf(why, whyn, "messages must be a non-empty array");
        return -1;
    }
    size_t n = 0;
    const me_json **M = collect(msgs, &n);
    if (!M) {
        snprintf(why, whyn, "out of memory");
        return -1;
    }
    r->n_messages = (long)n;
    /* keep only the newest images when there are more than the server takes */
    {
        int total = 0;
        for (size_t i = 0; i < n; i++) {
            const me_json *ct = me_json_at(M[i], "content");
            if (ct && ct->kind == ME_JSON_ARR)
                for (const me_json *p = ct->child; p; p = p->next)
                    total += is_image_part(part_type(p));
        }
        r->image_skip = total > ME_CHAT_MAX_IMAGES ? total - ME_CHAT_MAX_IMAGES : 0;
    }
    me_str *out = &r->prompt;
    rctx c = {out, r, &mk, why, whyn};
    const me_json *tools = me_json_at(body, "tools");
    int first_user = 1;
    cstate ns = {0, 0};
    long strip_idx = -1;
    const me_json *img_part = NULL; /* the moved image of the current user run */
    const me_json **calls = calloc(n * 64 + 1, sizeof *calls);
    const me_json **results = calloc(n + 1, sizeof *results);
    size_t ncalls = 0, nres = 0;
    int rc = -1;
    if (!calls || !results) {
        snprintf(why, whyn, "out of memory");
        goto done;
    }
    me_str_puts(out, mk.t[ME_MARK_BOS]);
    for (size_t idx = 0; idx < n; idx++) {
        const me_json *m = M[idx];
        const char *role = me_chat_role(m);
        const int first = idx == 0 || strcmp(me_chat_role(M[idx - 1]), role);
        const int last = idx + 1 == n || strcmp(me_chat_role(M[idx + 1]), role);
        if (first || !strcmp(role, "system"))
            ns.text = 0;
        if (first && (!strcmp(role, "user") || !strcmp(role, "assistant"))) {
            /* scan the run of consecutive messages with this role */
            int n_img = 0, n_text = 0, last_img = 0, think = 0;
            long rstrip = -1;
            const me_json *rimg = NULL;
            for (size_t mi = idx; mi < n && !strcmp(me_chat_role(M[mi]), role); mi++) {
                const me_json *x = M[mi];
                if (msg_reasoning(x))
                    think = 1;
                const me_json *ct = me_json_at(x, "content");
                if (ct && ct->kind == ME_JSON_STR) {
                    if (ct->str_len) {
                        n_text++;
                        rstrip = (long)mi;
                        last_img = 0;
                    }
                } else if (ct && ct->kind == ME_JSON_ARR) {
                    for (const me_json *p = ct->child; p; p = p->next) {
                        const char *ty = part_type(p);
                        const char *tx = me_json_str_at(p, "text", NULL);
                        if (!strcmp(ty, "text") && tx && *tx) {
                            n_text++;
                            last_img = 0;
                            rstrip = (long)mi;
                        } else if (is_image_part(ty)) {
                            n_img++;
                            last_img = 1;
                            rimg = p;
                        } else if (!strcmp(ty, "thinking")) {
                            think = 1;
                        }
                    }
                }
            }
            ns.img_first = !strcmp(role, "user") && n_img == 1 && last_img && n_text > 0;
            img_part = ns.img_first ? rimg : NULL;
            strip_idx = !strcmp(role, "assistant") && !think ? rstrip : -1;
        }
        if (!strcmp(role, "system")) {
            me_str_puts(out, mk.t[ME_MARK_SYS_OPEN]);
            if (put_content(&c, m, &ns, 0))
                goto done;
            me_str_puts(out, mk.t[ME_MARK_SYS_CLOSE]);
        } else if (!strcmp(role, "user")) {
            if (first_user) {
                first_user = 0;
                if (tools && tools->kind == ME_JSON_ARR && me_json_len(tools)) {
                    me_str_puts(out, mk.t[ME_MARK_TOOLS_OPEN]);
                    putc1(out, '[');
                    for (const me_json *tl = tools->child; tl; tl = tl->next) {
                        const me_json *fn = me_json_at(tl, "function");
                        const char *nm = fn ? me_json_str_at(fn, "name", "") : "";
                        const char *ds = fn ? me_json_str_at(fn, "description", NULL) : NULL;
                        const me_json *pa = fn ? me_json_at(fn, "parameters") : NULL;
                        me_str_puts(out, "{\"type\": \"function\", \"function\": {\"name\": ");
                        py_jstr(out, nm, strlen(nm));
                        me_str_puts(out, ", \"description\": ");
                        py_jstr(out, ds ? ds : "", ds ? strlen(ds) : 0);
                        me_str_puts(out, ", \"parameters\": ");
                        if (pa && pa->kind != ME_JSON_NULL && !(pa->kind == ME_JSON_OBJ && !pa->child))
                            py_jvalue(out, pa);
                        else
                            me_str_puts(out, "{}");
                        me_str_puts(out, "}}");
                        if (tl->next)
                            me_str_puts(out, ", ");
                    }
                    putc1(out, ']');
                    me_str_puts(out, mk.t[ME_MARK_TOOLS_CLOSE]);
                    r->tools_rendered = 1;
                }
                /* model settings: the json schema of response_format, then the effort */
                const me_json *schema = me_json_at(body, "json_schema");
                me_json any = {0};
                (void)any;
                const me_json *rf = me_json_at(body, "response_format");
                int object_schema = 0;
                if (!schema && rf && rf->kind == ME_JSON_OBJ) {
                    const char *ty = me_json_str_at(rf, "type", "");
                    if (!strcmp(ty, "json_schema")) {
                        const me_json *js = me_json_at(rf, "json_schema");
                        schema = js ? me_json_at(js, "schema") : NULL;
                    } else if (!strcmp(ty, "json_object")) {
                        object_schema = 1;
                    }
                }
                me_str_puts(out, mk.t[ME_MARK_SETTINGS_OPEN]);
                putc1(out, '{');
                if (schema && schema->kind != ME_JSON_NULL) {
                    me_str_puts(out, "\"json_schema\": ");
                    py_jvalue(out, schema);
                    me_str_puts(out, ", ");
                } else if (object_schema) {
                    me_str_puts(out, "\"json_schema\": {\"anyOf\": [{\"type\": \"object\"}, {\"type\": \"array\"}]}, ");
                }
                me_str_appendf(out, "\"reasoning_effort\": \"%s\"}", me_chat_effort_name(o));
                me_str_puts(out, mk.t[ME_MARK_SETTINGS_CLOSE]);
            }
            if (first) {
                me_str_puts(out, mk.t[ME_MARK_INST_OPEN]);
                if (ns.img_first && img_part && put_image(&c, img_part, "user"))
                    goto done;
            }
            if (put_content(&c, m, &ns, 0))
                goto done;
            if (last)
                me_str_puts(out, mk.t[ME_MARK_INST_CLOSE]);
        } else if (!strcmp(role, "assistant")) {
            const char *rs = msg_reasoning(m);
            if (rs) {
                me_str_puts(out, mk.t[ME_MARK_REASON_OPEN]);
                me_str_puts(out, rs);
                me_str_puts(out, mk.t[ME_MARK_REASON_CLOSE]);
                ns.text = 0;
                r->has_reasoning = 1;
            }
            if (put_content(&c, m, &ns, (long)idx == strip_idx))
                goto done;
            if (first)
                ncalls = 0;
            const me_json *tc = me_json_at(m, "tool_calls");
            if (tc && tc->kind == ME_JSON_ARR)
                for (const me_json *k = tc->child; k && ncalls < n * 64; k = k->next)
                    calls[ncalls++] = k;
            if (last) {
                for (size_t i = 0; i < ncalls; i++) {
                    const me_json *fn = me_json_at(calls[i], "function");
                    me_str_puts(out, mk.t[ME_MARK_CALLS]);
                    me_str_puts(out, fn ? me_json_str_at(fn, "name", "") : "");
                    me_str_puts(out, mk.t[ME_MARK_ARGS]);
                    put_args(out, fn);
                }
                if (!truthy(me_json_at(m, "prefix"), 0))
                    me_str_puts(out, mk.t[ME_MARK_TURN_CLOSE]);
            }
        } else if (!strcmp(role, "tool")) {
            results[nres++] = m;
            if (last) {
                /* results in the order of the calls that asked for them, then the rest */
                char *used = calloc(nres + 1, 1);
                for (size_t i = 0; i < ncalls; i++) {
                    const char *id = me_json_str_at(calls[i], "id", NULL);
                    if (!id || !*id)
                        continue;
                    for (size_t k = 0; k < nres; k++) {
                        const char *rid = me_json_str_at(results[k], "tool_call_id", NULL);
                        if (rid && !strcmp(rid, id)) {
                            cstate fresh = {0, 0};
                            me_str_puts(out, mk.t[ME_MARK_RESULTS_OPEN]);
                            if (put_content(&c, results[k], &fresh, 0)) {
                                free(used);
                                goto done;
                            }
                            me_str_puts(out, mk.t[ME_MARK_RESULTS_CLOSE]);
                            used[k] = 1;
                        }
                    }
                }
                for (size_t k = 0; k < nres; k++) {
                    const char *rid = me_json_str_at(results[k], "tool_call_id", NULL);
                    int known = 0;
                    if (rid && *rid)
                        for (size_t i = 0; i < ncalls; i++) {
                            const char *id = me_json_str_at(calls[i], "id", NULL);
                            if (id && !strcmp(id, rid))
                                known = 1;
                        }
                    if (!known) {
                        cstate fresh = {0, 0};
                        me_str_puts(out, mk.t[ME_MARK_RESULTS_OPEN]);
                        if (put_content(&c, results[k], &fresh, 0)) {
                            free(used);
                            goto done;
                        }
                        me_str_puts(out, mk.t[ME_MARK_RESULTS_CLOSE]);
                    }
                }
                free(used);
                nres = 0;
                ncalls = 0;
            }
        } else {
            snprintf(why, whyn, "Unsupported role: %s", role);
            goto done;
        }
    }
    rc = 0;
done:
    free(M);
    free(calls);
    free(results);
    return rc;
}

void me_chat_free(me_chat *r) {
    if (!r)
        return;
    me_str_free(&r->prompt);
    for (int i = 0; i < r->n_images; i++)
        free(r->image_buf[i]);
    memset(r, 0, sizeof *r);
}

/* --------------------------------------------------------------- turn parser
 *
 * The reply's grammar, in control tokens: an optional reasoning block, the answer text,
 * then zero or more calls - calls-marker, the function's name, optionally a call-id
 * marker and an id, the args-marker, the arguments as JSON - and eos. Only the ids move
 * the state, so no text the model writes can open a block. */

enum { ST_REASON, ST_ANSWER, ST_NAME, ST_CALLID, ST_ARGS };

struct me_turn {
    me_turn_cb cb;
    void *user;
    int state;
    int calls;
    int finished;
    int aborted;
    long reason_bytes;
    char id_prefix[64];
    char call_id[96];
    me_str name;
    me_str args;
    size_t a_sent; /* args bytes already streamed */
    me_str blank;  /* answer text that is only spaces, held until it has a side */
};

me_turn *me_turn_new(me_turn_cb cb, void *user, int starts_in_reasoning) {
    me_turn *t = calloc(1, sizeof *t);
    if (!t)
        return NULL;
    t->cb = cb;
    t->user = user;
    t->state = starts_in_reasoning ? ST_REASON : ST_ANSWER;
    snprintf(t->id_prefix, sizeof t->id_prefix, "%s", "call");
    return t;
}

void me_turn_set_id_prefix(me_turn *t, const char *prefix) {
    if (t && prefix && *prefix)
        snprintf(t->id_prefix, sizeof t->id_prefix, "%s", prefix);
}

void me_turn_set_tools(me_turn *t, const me_json *tools) {
    (void)t;
    (void)tools; /* JSON arguments need no schema to be read */
}

void me_turn_free(me_turn *t) {
    if (!t)
        return;
    me_str_free(&t->name);
    me_str_free(&t->args);
    me_str_free(&t->blank);
    free(t);
}

static int emit(me_turn *t, const me_turn_ev *ev) { return t->cb(t->user, ev); }

static int emit_text(me_turn *t, int kind, const char *utf8, int nbytes) {
    if (nbytes <= 0)
        return 0;
    if (kind == ME_TURN_REASONING)
        t->reason_bytes += nbytes;
    me_turn_ev ev = {.kind = kind, .utf8 = utf8, .nbytes = nbytes};
    return emit(t, &ev);
}

static int is_space(unsigned char c) {
    return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
}

/* Answer text, with a run of blanks held until text follows it: the blank between an
 * answer and a call (or the end of the turn) is punctuation, not answer. */
static int emit_answer(me_turn *t, const char *utf8, int nbytes) {
    me_str_append(&t->blank, utf8, (size_t)nbytes);
    size_t keep = t->blank.len;
    while (keep && is_space((unsigned char)t->blank.p[keep - 1]))
        keep--;
    if (!keep)
        return 0;
    int rc = emit_text(t, ME_TURN_CONTENT, t->blank.p, (int)keep);
    memmove(t->blank.p, t->blank.p + keep, t->blank.len - keep);
    t->blank.len -= keep;
    return rc;
}

static void drop_blank(me_turn *t) { t->blank.len = 0; }

/* the arguments streamed so far stop short of trailing blanks, so that every piece
 * is a prefix of the object reported at the close */
static int args_stream(me_turn *t) {
    size_t end = t->args.len;
    while (end > t->a_sent && is_space((unsigned char)t->args.p[end - 1]))
        end--;
    size_t start = t->a_sent;
    if (start == 0)
        while (start < end && is_space((unsigned char)t->args.p[start]))
            start++;
    if (end <= start)
        return 0;
    if (t->a_sent == 0 && start > 0) {
        /* leading blanks are not part of the object */
        memmove(t->args.p, t->args.p + start, t->args.len - start);
        t->args.len -= start;
        end -= start;
        start = 0;
    }
    me_turn_ev ev = {.kind = ME_TURN_CALL_ARGS_PART, .utf8 = t->args.p + start,
                     .nbytes = (int)(end - start), .index = t->calls};
    t->a_sent = end;
    return emit(t, &ev);
}

static int open_call(me_turn *t) {
    snprintf(t->call_id, sizeof t->call_id, "%.60s-%d", t->id_prefix, t->calls);
    size_t nl = t->name.len, s = 0;
    while (s < nl && is_space((unsigned char)t->name.p[s]))
        s++;
    while (nl > s && is_space((unsigned char)t->name.p[nl - 1]))
        nl--;
    me_turn_ev ev = {.kind = ME_TURN_CALL_OPEN, .index = t->calls, .name = t->name.p + s,
                     .name_len = (int)(nl - s), .call_id = t->call_id};
    t->args.len = 0;
    t->a_sent = 0;
    return emit(t, &ev);
}

static int close_call(me_turn *t) {
    size_t n = t->args.len;
    while (n && is_space((unsigned char)t->args.p[n - 1]))
        n--;
    me_str whole = {0};
    if (!n)
        me_str_puts(&whole, "{}");
    else
        me_str_append(&whole, t->args.p, n);
    me_json *chk = me_json_parse(whole.p, whole.len, NULL, 0);
    if (!chk)
        t->aborted = 1; /* not JSON: the client is told the turn ran out, not given a call */
    me_json_free(chk);
    me_turn_ev ev = {.kind = ME_TURN_CALL_ARGS, .utf8 = whole.p, .nbytes = (int)whole.len,
                     .index = t->calls, .call_id = t->call_id};
    int rc = emit(t, &ev);
    me_str_free(&whole);
    me_turn_ev cl = {.kind = ME_TURN_CALL_CLOSE, .index = t->calls};
    rc |= emit(t, &cl);
    t->calls++;
    t->name.len = 0;
    t->args.len = 0;
    t->a_sent = 0;
    return rc;
}

static int finish_turn(me_turn *t) {
    if (t->finished)
        return 0;
    int rc = 0;
    if (t->state == ST_ARGS)
        rc = close_call(t);
    else if (t->state == ST_NAME || t->state == ST_CALLID)
        t->aborted = 1; /* a call that never reached its arguments */
    drop_blank(t);
    t->finished = 1;
    me_turn_ev ev = {.kind = ME_TURN_STOP, .finish = t->calls ? "tool_calls" : "stop"};
    rc |= emit(t, &ev);
    t->state = ST_ANSWER;
    return rc;
}

int me_turn_token(me_turn *t, int id, const char *utf8, int nbytes) {
    if (!t || t->finished)
        return t ? 1 : -1;
    /* A control token reaches the parser without text (src/engine.c reports specials
     * with no bytes); only such a token can move the state, so a vocabulary whose
     * ordinary tokens have small ids is read as text. */
    if (nbytes > 0)
        goto text;
    switch (id) {
    case ME_MARK_REASON_OPEN:
        if (t->state == ST_ANSWER) {
            drop_blank(t);
            t->state = ST_REASON;
        }
        return 0;
    case ME_MARK_REASON_CLOSE:
        if (t->state == ST_REASON)
            t->state = ST_ANSWER;
        return 0;
    case ME_MARK_CALLS: {
        int rc = 0;
        if (t->state == ST_ARGS)
            rc = close_call(t);
        drop_blank(t);
        t->name.len = 0;
        t->state = ST_NAME;
        return rc;
    }
    case ME_MARK_CALL_ID:
        if (t->state == ST_NAME)
            t->state = ST_CALLID;
        return 0;
    case ME_MARK_ARGS:
        if (t->state == ST_NAME || t->state == ST_CALLID) {
            t->state = ST_ARGS;
            return open_call(t);
        }
        return 0;
    case ME_MARK_TURN_CLOSE:
        finish_turn(t);
        return 1;
    case ME_MARK_INST_OPEN:
    case ME_MARK_RESULTS_OPEN:
    case ME_MARK_SYS_OPEN:
    case ME_MARK_TOOLS_OPEN:
    case ME_MARK_BOS:
        /* the model starting someone else's turn: this one is over */
        finish_turn(t);
        return 1;
    default:
        break;
    }
    return 0; /* any other control token carries no text */
text:
    switch (t->state) {
    case ST_REASON:
        return emit_text(t, ME_TURN_REASONING, utf8, nbytes);
    case ST_ANSWER:
        return emit_answer(t, utf8, nbytes);
    case ST_NAME:
        me_str_append(&t->name, utf8, (size_t)nbytes);
        return 0;
    case ST_CALLID:
        return 0;
    case ST_ARGS:
        me_str_append(&t->args, utf8, (size_t)nbytes);
        return args_stream(t);
    }
    return 0;
}

int me_turn_end(me_turn *t) {
    if (!t)
        return -1;
    if (!t->finished && (t->state == ST_ARGS || t->state == ST_NAME || t->state == ST_CALLID))
        t->aborted = 1; /* cut off inside a call: length, not a call */
    if (!t->finished && t->state == ST_ARGS) {
        t->state = ST_ANSWER; /* the half call is not reported */
        t->finished = 1;
        me_turn_ev ev = {.kind = ME_TURN_STOP, .finish = t->calls ? "tool_calls" : "length"};
        return emit(t, &ev);
    }
    return finish_turn(t);
}

int me_turn_aborted(const me_turn *t) { return t ? t->aborted : 0; }

long me_turn_reasoning_bytes(const me_turn *t) { return t ? t->reason_bytes : 0; }
