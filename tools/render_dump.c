/* Render one chat request through me_chat_render and write the prompt to stdout,
 * byte for byte, so tools/check_template.py can hold it against the checkpoint's own
 * Jinja template. Reads only the metadata of the GGUF it is given (the tokenizer
 * needs the vocabulary for the control-token texts), never a weight.
 *
 *   render_dump <volume1.gguf> <body.json>
 */
#include "chat.h"
#include "json.h"
#include "me.h"

#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv) {
    if (argc != 3) {
        fprintf(stderr, "usage: %s <volume1.gguf> <body.json>\n", argv[0]);
        return 2;
    }
    me_model *m = me_open(argv[1], ME_STAGE_MMAP);
    if (!m) {
        fprintf(stderr, "open %s: %s\n", argv[1], me_strerror());
        return 1;
    }
    char err[512] = { 0 };
    me_tok *t = me_tok_open(m, err, sizeof err);
    if (!t) {
        fprintf(stderr, "tokenizer: %s\n", err);
        return 1;
    }
    FILE *fp = fopen(argv[2], "rb");
    if (!fp) {
        perror(argv[2]);
        return 1;
    }
    fseek(fp, 0, SEEK_END);
    long n = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    char *buf = malloc((size_t)n + 1);
    if (!buf || fread(buf, 1, (size_t)n, fp) != (size_t)n) {
        fprintf(stderr, "read %s failed\n", argv[2]);
        return 1;
    }
    fclose(fp);
    me_json *body = me_json_parse(buf, (size_t)n, err, sizeof err);
    if (!body) {
        fprintf(stderr, "json: %s\n", err);
        return 1;
    }
    me_chat_opts o = { 0 };
    if (me_chat_opts_from_body(body, &o, err, sizeof err)) {
        fprintf(stderr, "opts: %s\n", err);
        return 1;
    }
    {
        const char *v = getenv("RENDER_VISION");
        o.vision = v && *v == '1';
    }
    me_chat r = { 0 };
    if (me_chat_render(t, body, &o, &r, err, sizeof err)) {
        fprintf(stderr, "render: %s\n", err);
        return 1;
    }
    fwrite(r.prompt.p, 1, r.prompt.len, stdout);
    me_chat_free(&r);
    me_json_free(body);
    free(buf);
    return 0;
}
