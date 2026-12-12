#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

// zero-python c11 packer: extracts float32 weights from official deepfilternet3 onnx files into .dfw

typedef struct {
    char name[96];
    float *data;
    size_t count;
} tensorRec;

typedef struct {
    tensorRec *items;
    size_t len;
    size_t cap;
} tensorList;

static void listPush(tensorList *list, const char *prefix, const char *name, const float *src, size_t count) {
    if (list->len == list->cap) {
        list->cap = list->cap ? list->cap * 2 : 64;
        list->items = (tensorRec *)realloc(list->items, list->cap * sizeof(tensorRec));
    }
    tensorRec *r = &list->items[list->len++];
    snprintf(r->name, sizeof(r->name), "%.8s/%.85s", prefix, name);
    r->data = (float *)malloc(count * sizeof(float));
    memcpy(r->data, src, count * sizeof(float));
    r->count = count;
}

static size_t readVarint(const uint8_t *buf, size_t len, size_t pos, uint64_t *out) {
    uint64_t val = 0;
    int shift = 0;
    while (pos < len) {
        uint8_t b = buf[pos++];
        val |= (uint64_t)(b & 0x7fu) << shift;
        if (!(b & 0x80u)) break;
        shift += 7;
    }
    *out = val;
    return pos;
}

static size_t skipField(const uint8_t *buf, size_t len, size_t pos, int wire) {
    uint64_t v = 0;
    if (wire == 0) return readVarint(buf, len, pos, &v);
    if (wire == 1) return pos + 8;
    if (wire == 2) {
        pos = readVarint(buf, len, pos, &v);
        return pos + (size_t)v;
    }
    if (wire == 5) return pos + 4;
    return len;
}

static int parseTensorProto(const uint8_t *buf, size_t len, char *nameOut, size_t nameCap, float **dataOut, size_t *countOut) {
    size_t pos = 0;
    uint64_t dtype = 0;
    const uint8_t *rawPtr = NULL;
    size_t rawLen = 0;
    float *fVec = NULL;
    size_t fLen = 0, fCap = 0;
    nameOut[0] = '\0';

    while (pos < len) {
        uint64_t tag = 0;
        pos = readVarint(buf, len, pos, &tag);
        int field = (int)(tag >> 3);
        int wire = (int)(tag & 7u);

        if (field == 2 && wire == 0) {
            pos = readVarint(buf, len, pos, &dtype);
        } else if (field == 4 && wire == 5) {
            if (fLen == fCap) { fCap = fCap ? fCap * 2 : 16; fVec = (float *)realloc(fVec, fCap * sizeof(float)); }
            memcpy(&fVec[fLen++], buf + pos, 4);
            pos += 4;
        } else if (field == 4 && wire == 2) {
            uint64_t blen = 0;
            pos = readVarint(buf, len, pos, &blen);
            size_t n = (size_t)blen / 4;
            if (fLen + n > fCap) { fCap = fLen + n; fVec = (float *)realloc(fVec, fCap * sizeof(float)); }
            memcpy(fVec + fLen, buf + pos, n * 4);
            fLen += n;
            pos += (size_t)blen;
        } else if (field == 8 && wire == 2) {
            uint64_t slen = 0;
            pos = readVarint(buf, len, pos, &slen);
            size_t cp = (size_t)slen < nameCap - 1 ? (size_t)slen : nameCap - 1;
            memcpy(nameOut, buf + pos, cp);
            nameOut[cp] = '\0';
            pos += (size_t)slen;
        } else if (field == 9 && wire == 2) {
            uint64_t blen = 0;
            pos = readVarint(buf, len, pos, &blen);
            rawPtr = buf + pos;
            rawLen = (size_t)blen;
            pos += (size_t)blen;
        } else {
            pos = skipField(buf, len, pos, wire);
        }
    }

    if (dtype != 1) {
        free(fVec);
        return 0;
    }
    if (rawPtr && rawLen >= 4) {
        size_t n = rawLen / 4;
        float *out = (float *)malloc(n * sizeof(float));
        memcpy(out, rawPtr, n * 4);
        free(fVec);
        *dataOut = out;
        *countOut = n;
        return 1;
    }
    if (fVec && fLen > 0) {
        *dataOut = fVec;
        *countOut = fLen;
        return 1;
    }
    free(fVec);
    return 0;
}

static void parseConstantNode(const uint8_t *buf, size_t len, const char *prefix, tensorList *list) {
    size_t pos = 0;
    char opType[32] = {0};
    char outName[96] = {0};
    const uint8_t *tBuf = NULL;
    size_t tLen = 0;

    while (pos < len) {
        uint64_t tag = 0;
        pos = readVarint(buf, len, pos, &tag);
        int field = (int)(tag >> 3);
        int wire = (int)(tag & 7u);

        if (field == 2 && wire == 2 && outName[0] == '\0') {
            uint64_t slen = 0;
            pos = readVarint(buf, len, pos, &slen);
            size_t cp = (size_t)slen < sizeof(outName) - 1 ? (size_t)slen : sizeof(outName) - 1;
            memcpy(outName, buf + pos, cp);
            outName[cp] = '\0';
            pos += (size_t)slen;
        } else if (field == 4 && wire == 2) {
            uint64_t slen = 0;
            pos = readVarint(buf, len, pos, &slen);
            size_t cp = (size_t)slen < sizeof(opType) - 1 ? (size_t)slen : sizeof(opType) - 1;
            memcpy(opType, buf + pos, cp);
            opType[cp] = '\0';
            pos += (size_t)slen;
        } else if (field == 5 && wire == 2) {
            uint64_t alen = 0;
            pos = readVarint(buf, len, pos, &alen);
            const uint8_t *ab = buf + pos;
            size_t apos = 0;
            char aName[32] = {0};
            const uint8_t *candBuf = NULL;
            size_t candLen = 0;
            while (apos < (size_t)alen) {
                uint64_t atag = 0;
                apos = readVarint(ab, (size_t)alen, apos, &atag);
                int af = (int)(atag >> 3), aw = (int)(atag & 7u);
                if (af == 1 && aw == 2) {
                    uint64_t sl = 0;
                    apos = readVarint(ab, (size_t)alen, apos, &sl);
                    size_t cp = (size_t)sl < sizeof(aName) - 1 ? (size_t)sl : sizeof(aName) - 1;
                    memcpy(aName, ab + apos, cp);
                    aName[cp] = '\0';
                    apos += (size_t)sl;
                } else if (af == 5 && aw == 2) {
                    uint64_t bl = 0;
                    apos = readVarint(ab, (size_t)alen, apos, &bl);
                    candBuf = ab + apos;
                    candLen = (size_t)bl;
                    apos += (size_t)bl;
                } else {
                    apos = skipField(ab, (size_t)alen, apos, aw);
                }
            }
            if (strcmp(aName, "value") == 0 && candBuf) {
                tBuf = candBuf;
                tLen = candLen;
            }
            pos += (size_t)alen;
        } else {
            pos = skipField(buf, len, pos, wire);
        }
    }

    if (strcmp(opType, "Constant") == 0 && tBuf && outName[0]) {
        char dummy[96];
        float *data = NULL;
        size_t count = 0;
        if (parseTensorProto(tBuf, tLen, dummy, sizeof(dummy), &data, &count)) {
            if (count >= 16) { // keep gru weight/bias constant tensors, skip scalar constants
                listPush(list, prefix, outName, data, count);
            }
            free(data);
        }
    }
}

static int extractOnnxFile(const char *path, const char *prefix, tensorList *list) {
    FILE *f = fopen(path, "rb");
    if (!f) { perror(path); return -1; }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (!buf || fread(buf, 1, (size_t)sz, f) != (size_t)sz) {
        free(buf); fclose(f); return -2;
    }
    fclose(f);

    // find graph field (field 7) in modelproto
    const uint8_t *gBuf = NULL;
    size_t gLen = 0, pos = 0;
    while (pos < (size_t)sz) {
        uint64_t tag = 0;
        pos = readVarint(buf, (size_t)sz, pos, &tag);
        int field = (int)(tag >> 3), wire = (int)(tag & 7u);
        if (field == 7 && wire == 2) {
            uint64_t bl = 0;
            pos = readVarint(buf, (size_t)sz, pos, &bl);
            gBuf = buf + pos;
            gLen = (size_t)bl;
            break;
        }
        pos = skipField(buf, (size_t)sz, pos, wire);
    }
    if (!gBuf) { free(buf); return -3; }

    pos = 0;
    while (pos < gLen) {
        uint64_t tag = 0;
        pos = readVarint(gBuf, gLen, pos, &tag);
        int field = (int)(tag >> 3), wire = (int)(tag & 7u);
        if (field == 5 && wire == 2) {
            uint64_t bl = 0;
            pos = readVarint(gBuf, gLen, pos, &bl);
            char tName[96];
            float *data = NULL;
            size_t count = 0;
            if (parseTensorProto(gBuf + pos, (size_t)bl, tName, sizeof(tName), &data, &count)) {
                listPush(list, prefix, tName, data, count);
                free(data);
            }
            pos += (size_t)bl;
        } else if (field == 1 && wire == 2) {
            uint64_t bl = 0;
            pos = readVarint(gBuf, gLen, pos, &bl);
            parseConstantNode(gBuf + pos, (size_t)bl, prefix, list);
            pos += (size_t)bl;
        } else {
            pos = skipField(gBuf, gLen, pos, wire);
        }
    }

    free(buf);
    return 0;
}

int main(int argc, char **argv) {
    if (argc < 5) {
        fprintf(stderr, "usage: onnx2dfw <enc.onnx> <erb_dec.onnx> <df_dec.onnx> <out.dfw>\n");
        return 1;
    }

    tensorList list = {0};
    if (extractOnnxFile(argv[1], "enc", &list) != 0 ||
        extractOnnxFile(argv[2], "erb", &list) != 0 ||
        extractOnnxFile(argv[3], "df",  &list) != 0) {
        fprintf(stderr, "failed to parse onnx inputs\n");
        return 1;
    }

    FILE *out = fopen(argv[4], "wb");
    if (!out) { perror(argv[4]); return 1; }

    const char magic[9] = "VOXDFW01";
    uint32_t count = (uint32_t)list.len;
    uint32_t reserved = 0;
    fwrite(magic, 1, 8, out);
    fwrite(&count, 4, 1, out);
    fwrite(&reserved, 4, 1, out);

    // index entries: 96 bytes name + 8 bytes byteOffset + 8 bytes floatCount = 112 bytes each
    uint64_t headerEnd = 16ull + (uint64_t)count * 112ull;
    uint64_t curOff = (headerEnd + 63ull) & ~63ull;
    for (size_t i = 0; i < list.len; ++i) {
        uint64_t fc = (uint64_t)list.items[i].count;
        fwrite(list.items[i].name, 1, 96, out);
        fwrite(&curOff, 8, 1, out);
        fwrite(&fc, 8, 1, out);
        curOff += ((fc * 4ull) + 63ull) & ~63ull;
    }

    // pad to 64-byte boundary and write tensor payloads
    uint8_t zeros[64] = {0};
    uint64_t pos = headerEnd;
    if (pos & 63ull) {
        size_t pad = (size_t)(64ull - (pos & 63ull));
        fwrite(zeros, 1, pad, out);
        pos += pad;
    }
    size_t totalFloats = 0;
    for (size_t i = 0; i < list.len; ++i) {
        size_t bytes = list.items[i].count * 4;
        fwrite(list.items[i].data, 1, bytes, out);
        pos += bytes;
        if (bytes & 63u) {
            size_t pad = 64u - (bytes & 63u);
            fwrite(zeros, 1, pad, out);
            pos += pad;
        }
        totalFloats += list.items[i].count;
        free(list.items[i].data);
    }
    free(list.items);
    fclose(out);

    printf("packed %u tensors (%zu floats, %.2f MiB) -> %s\n",
           count, totalFloats, (double)pos / (1024.0 * 1024.0), argv[4]);
    return 0;
}
