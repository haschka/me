/* me-tok MODEL FILE: encode every record of FILE (records separated by the byte 0x1e)
 * with the engine's tokenizer and print one line of ids per record. Metadata only. */
#include "me.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s MODEL FILE\n", argv[0]);
        return 2;
    }
    me_model *m = me_open(argv[1], ME_STAGE_MMAP | ME_STAGE_DESCRIBE);
    if (!m)
        return 1;
    char err[256];
    me_tok *t = me_tok_open(m, err, sizeof err);
    if (!t) {
        fprintf(stderr, "tokenizer: %s\n", err);
        return 1;
    }
    FILE *fp = fopen(argv[2], "rb");
    if (!fp)
        return 1;
    fseek(fp, 0, SEEK_END);
    long n = ftell(fp);
    fseek(fp, 0, SEEK_SET);
    char *buf = malloc(n + 1);
    if (fread(buf, 1, n, fp) != (size_t)n)
        return 1;
    buf[n] = 0;
    int *ids = malloc(sizeof(int) * (n + 16));
    for (char *p = buf;;) {
        char *e = strchr(p, 0x1e);
        if (e)
            *e = 0;
        long k = me_tok_encode(t, p, ids, n + 16);
        for (long i = 0; i < k; i++)
            printf(i ? " %d" : "%d", ids[i]);
        printf("\n");
        if (!e)
            break;
        p = e + 1;
    }
    return 0;
}
