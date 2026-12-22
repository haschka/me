/* The reply parser (src/chat.c, me_turn_*) against synthetic token streams of the v15
 * grammar: the control ids it switches on, and text pieces split the way a byte-level
 * vocabulary splits them. No checkpoint: the renderer is held to the file's own template
 * by `make template` instead.
 *
 *   ./bin/me-bench-chat
 */
#include "chat.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static int fails;
static void check(int ok, const char *what) {
    printf("  %-4s %s\n", ok ? "ok" : "FAIL", what);
    if (!ok)
        fails++;
}

typedef struct {
    me_str content, reasoning, args_parts, args_whole, names;
    int opens, closes, stops, dropped, nparts;
    char finish[32];
    int prefix_ok; /* every streamed piece was a prefix of the object reported at close */
} rec;

static int on_ev(void *u, const me_turn_ev *ev) {
    rec *r = u;
    switch (ev->kind) {
    case ME_TURN_CONTENT: me_str_append(&r->content, ev->utf8, ev->nbytes); break;
    case ME_TURN_REASONING: me_str_append(&r->reasoning, ev->utf8, ev->nbytes); break;
    case ME_TURN_CALL_OPEN:
        r->opens++;
        r->args_parts.len = 0;
        me_str_append(&r->names, ev->name, ev->name_len);
        me_str_puts(&r->names, "|");
        break;
    case ME_TURN_CALL_ARGS_PART:
        me_str_append(&r->args_parts, ev->utf8, ev->nbytes);
        r->nparts++;
        break;
    case ME_TURN_CALL_ARGS:
        if (r->args_parts.len > (size_t)ev->nbytes ||
            memcmp(r->args_parts.p ? r->args_parts.p : "", ev->utf8, r->args_parts.len))
            r->prefix_ok = 0;
        me_str_append(&r->args_whole, ev->utf8, ev->nbytes);
        me_str_puts(&r->args_whole, "|");
        break;
    case ME_TURN_CALL_CLOSE: r->closes++; break;
    case ME_TURN_STOP:
        r->stops++;
        snprintf(r->finish, sizeof r->finish, "%s", ev->finish ? ev->finish : "");
        break;
    case ME_TURN_CALL_DROPPED: r->dropped++; break;
    }
    return 0;
}

/* a stream: positive entries < 1000 are control ids, -1 marks text from `txt` */
typedef struct {
    int id;
    const char *text;
} piece;

#define T(s) {5000, s}
#define C(id) {id, ""}

/* the record outlives the call: a turn kept past it (out_t) still writes to it */
static rec g_rec[16];
static int g_nrec;

static rec *run(const piece *p, int n, int end_explicit, me_turn **out_t) {
    rec *r = &g_rec[g_nrec++ % 16];
    memset(r, 0, sizeof *r);
    r->prefix_ok = 1;
    me_turn *t = me_turn_new(on_ev, r, 0);
    me_turn_set_id_prefix(t, "chatcmpl-x");
    for (int i = 0; i < n; i++)
        if (me_turn_token(t, p[i].id, p[i].text, (int)strlen(p[i].text)))
            break;
    if (end_explicit)
        me_turn_end(t);
    if (out_t)
        *out_t = t;
    else
        me_turn_free(t);
    return r;
}

static int eq(const me_str *s, const char *want) {
    const size_t n = strlen(want);
    return s->len == n && (!n || !memcmp(s->p, want, n));
}

int main(void) {
    printf("reply parser, v15 grammar\n");
    {
        piece p[] = {T("The capital"), T(" of Austria"), T(" is Vienna."), C(ME_MARK_TURN_CLOSE)};
        rec *rp = run(p, 4, 1, NULL);
        check(eq(&rp->content, "The capital of Austria is Vienna.") && !rp->reasoning.len &&
                  rp->stops == 1 && !strcmp(rp->finish, "stop"),
              "a plain answer, stopped by eos");
    }
    {
        piece p[] = {C(ME_MARK_REASON_OPEN), T("Simple"), T(" question."), C(ME_MARK_REASON_CLOSE),
                     T("Vienna."), C(ME_MARK_TURN_CLOSE)};
        rec *rp = run(p, 6, 1, NULL);
        check(eq(&rp->reasoning, "Simple question.") && eq(&rp->content, "Vienna."),
              "reasoning block, then the answer");
    }
    {
        piece p[] = {C(ME_MARK_REASON_OPEN), T("Need the file."), C(ME_MARK_REASON_CLOSE),
                     C(ME_MARK_CALLS), T("read"), T("_file"), C(ME_MARK_ARGS), T("{\"path\""),
                     T(": \"a"), T(".txt\"}"), C(ME_MARK_TURN_CLOSE)};
        rec *rp = run(p, 11, 1, NULL);
        check(rp->opens == 1 && rp->closes == 1 && eq(&rp->names, "read_file|") &&
                  eq(&rp->args_whole, "{\"path\": \"a.txt\"}|") && !strcmp(rp->finish, "tool_calls") &&
                  !rp->content.len,
              "one call: name, JSON arguments, finish tool_calls");
        check(rp->prefix_ok && rp->nparts >= 2, "arguments stream in pieces, each a prefix of the whole");
    }
    {
        piece p[] = {T("Let me check both."), T("\n\n"), C(ME_MARK_CALLS), T("read_file"),
                     C(ME_MARK_ARGS), T("{\"path\": \"a\"}"), C(ME_MARK_CALLS), T("bash"),
                     C(ME_MARK_ARGS), T("{\"cmd\": \"ls\"}  "), C(ME_MARK_TURN_CLOSE)};
        rec *rp = run(p, 11, 1, NULL);
        check(rp->opens == 2 && rp->closes == 2 && eq(&rp->names, "read_file|bash|") &&
                  eq(&rp->args_whole, "{\"path\": \"a\"}|{\"cmd\": \"ls\"}|"),
              "two calls in one turn, trailing blanks off the arguments");
        check(eq(&rp->content, "Let me check both."),
              "the blank between the answer and the calls is not answer text");
    }
    {
        piece p[] = {C(ME_MARK_CALLS), T("bash"), C(ME_MARK_CALL_ID), T("abc123XYZ"), C(ME_MARK_ARGS),
                     T("{}"), C(ME_MARK_TURN_CLOSE)};
        rec *rp = run(p, 7, 1, NULL);
        check(rp->opens == 1 && eq(&rp->names, "bash|") && eq(&rp->args_whole, "{}|"),
              "a call-id marker between name and arguments is skipped");
    }
    {
        piece p[] = {C(ME_MARK_CALLS), T("noargs"), C(ME_MARK_ARGS), C(ME_MARK_TURN_CLOSE)};
        rec *rp = run(p, 4, 1, NULL);
        check(rp->opens == 1 && eq(&rp->args_whole, "{}|"), "empty arguments are the empty object");
    }
    {
        me_turn *t;
        piece p[] = {C(ME_MARK_CALLS), T("bash"), C(ME_MARK_ARGS), T("{\"cmd\": \"ls -")};
        rec *rp = run(p, 4, 0, &t);
        me_turn_end(t);
        check(me_turn_aborted(t) && rp->closes == 0, "a call cut off by the token limit is not reported");
        me_turn_free(t);
    }
    {
        me_turn *t;
        piece p[] = {C(ME_MARK_CALLS), T("bash"), C(ME_MARK_ARGS), T("{not json"), C(ME_MARK_TURN_CLOSE)};
        rec *rp = run(p, 5, 1, &t);
        check(me_turn_aborted(t) && rp->closes == 1, "arguments that are not JSON mark the turn aborted");
        me_turn_free(t);
    }
    {
        piece p[] = {T("Done."), C(ME_MARK_INST_OPEN), T("ignored")};
        rec *rp = run(p, 3, 1, NULL);
        check(eq(&rp->content, "Done.") && rp->stops == 1, "a turn the model ends by opening another is over");
    }
    {
        piece p[] = {T("a"), T("  "), T("b  "), C(ME_MARK_TURN_CLOSE)};
        rec *rp = run(p, 4, 1, NULL);
        check(eq(&rp->content, "a  b"), "inner blanks kept, trailing blanks of the turn dropped");
    }
    {
        piece p[] = {T("x"), {20, ""}, T("y"), C(ME_MARK_TURN_CLOSE)};
        rec *rp = run(p, 4, 1, NULL);
        check(eq(&rp->content, "xy"), "an unknown control token adds nothing");
    }
    {
        /* a vocabulary whose ordinary tokens have small ids: text is text */
        piece p[] = {{3, "small"}, {9, " ids"}, C(ME_MARK_TURN_CLOSE)};
        rec *rp = run(p, 3, 1, NULL);
        check(eq(&rp->content, "small ids"), "a token with text is text, whatever its id");
    }
    printf("%s (%d failures)\n", fails ? "FAIL" : "PASS", fails);
    return fails ? 1 : 0;
}
