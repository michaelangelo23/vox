#include "vox.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint16_t readU16Le(const uint8_t *p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

static uint32_t readU32Le(const uint8_t *p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static void writeU16Le(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xffu);
    p[1] = (uint8_t)((v >> 8) & 0xffu);
}

static void writeU32Le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xffu);
    p[1] = (uint8_t)((v >> 8) & 0xffu);
    p[2] = (uint8_t)((v >> 16) & 0xffu);
    p[3] = (uint8_t)((v >> 24) & 0xffu);
}

int readWavFile(const char *path, voxAudio *out) {
    memset(out, 0, sizeof(*out));
    FILE *f = fopen(path, "rb");
    if (!f) {
        return -1;
    }

    uint8_t riff[12];
    if (fread(riff, 1, 12, f) != 12 ||
        memcmp(riff, "RIFF", 4) != 0 ||
        memcmp(riff + 8, "WAVE", 4) != 0) {
        fclose(f);
        return -2;
    }

    int hasFmt = 0;
    uint16_t audioFmt = 0;
    uint16_t channels = 0;
    uint32_t sampleRate = 0;
    uint16_t bitsPerSample = 0;
    uint8_t *rawData = NULL;
    uint32_t dataBytes = 0;

    // scan subchunks to tolerate list/junk/fact headers
    uint8_t hdr[8];
    while (fread(hdr, 1, 8, f) == 8) {
        uint32_t chunkSize = readU32Le(hdr + 4);
        if (memcmp(hdr, "fmt ", 4) == 0) {
            if (chunkSize < 16) {
                free(rawData);
                fclose(f);
                return -3;
            }
            uint8_t *fmtBuf = (uint8_t *)malloc(chunkSize);
            if (!fmtBuf || fread(fmtBuf, 1, chunkSize, f) != chunkSize) {
                free(fmtBuf);
                free(rawData);
                fclose(f);
                return -3;
            }
            audioFmt = readU16Le(fmtBuf + 0);
            channels = readU16Le(fmtBuf + 2);
            sampleRate = readU32Le(fmtBuf + 4);
            bitsPerSample = readU16Le(fmtBuf + 14);
            if (audioFmt == 0xfffe && chunkSize >= 40) {
                audioFmt = readU16Le(fmtBuf + 24);
            }
            hasFmt = 1;
            free(fmtBuf);
        } else if (memcmp(hdr, "data", 4) == 0) {
            rawData = (uint8_t *)malloc(chunkSize);
            if (!rawData || fread(rawData, 1, chunkSize, f) != chunkSize) {
                free(rawData);
                fclose(f);
                return -4;
            }
            dataBytes = chunkSize;
            break;
        } else {
            if (fseek(f, (long)chunkSize, SEEK_CUR) != 0) {
                break;
            }
        }
        if (chunkSize & 1u) {
            fseek(f, 1, SEEK_CUR);
        }
    }
    fclose(f);

    if (!hasFmt || !rawData || channels < 1 || channels > 8 || sampleRate == 0) {
        free(rawData);
        return -5;
    }

    int bytesPerSample = bitsPerSample / 8;
    if ((audioFmt != 1 && audioFmt != 3) ||
        (audioFmt == 1 && bitsPerSample != 16 && bitsPerSample != 24) ||
        (audioFmt == 3 && bitsPerSample != 32)) {
        free(rawData);
        return -6;
    }

    size_t totalSamples = dataBytes / (size_t)bytesPerSample;
    size_t frameCount = totalSamples / (size_t)channels;
    float *samples = (float *)malloc(frameCount * (size_t)channels * sizeof(float));
    if (!samples) {
        free(rawData);
        return -7;
    }

    if (audioFmt == 1 && bitsPerSample == 16) {
        const float inv = 1.0f / 32768.0f;
        for (size_t i = 0; i < frameCount * (size_t)channels; ++i) {
            int16_t v = (int16_t)readU16Le(rawData + i * 2);
            samples[i] = (float)v * inv;
        }
    } else if (audioFmt == 1 && bitsPerSample == 24) {
        const float inv = 1.0f / 8388608.0f;
        for (size_t i = 0; i < frameCount * (size_t)channels; ++i) {
            const uint8_t *p = rawData + i * 3;
            int32_t v = (int32_t)((uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16));
            if (v & 0x800000) {
                v |= ~0xffffff;
            }
            samples[i] = (float)v * inv;
        }
    } else {
        memcpy(samples, rawData, frameCount * (size_t)channels * sizeof(float));
    }

    free(rawData);
    out->samples = samples;
    out->frameCount = frameCount;
    out->sampleRate = (int)sampleRate;
    out->channels = (int)channels;
    out->bitsPerSample = (int)bitsPerSample;
    return 0;
}

int writeWavFile(const char *path, const voxAudio *audio, int bitsPerSample) {
    if (!audio || !audio->samples || audio->channels < 1 || audio->sampleRate <= 0) {
        return -1;
    }
    if (bitsPerSample != 16 && bitsPerSample != 24 && bitsPerSample != 32) {
        bitsPerSample = 16;
    }

    FILE *f = fopen(path, "wb");
    if (!f) {
        return -2;
    }

    uint16_t audioFmt = (bitsPerSample == 32) ? 3 : 1;
    uint16_t blockAlign = (uint16_t)(audio->channels * (bitsPerSample / 8));
    size_t totalSamples = audio->frameCount * (size_t)audio->channels;
    uint32_t dataBytes = (uint32_t)(audio->frameCount * blockAlign);
    uint32_t riffSize = 36u + dataBytes;

    uint8_t hdr[44];
    memcpy(hdr + 0, "RIFF", 4);
    writeU32Le(hdr + 4, riffSize);
    memcpy(hdr + 8, "WAVE", 4);
    memcpy(hdr + 12, "fmt ", 4);
    writeU32Le(hdr + 16, 16u);
    writeU16Le(hdr + 20, audioFmt);
    writeU16Le(hdr + 22, (uint16_t)audio->channels);
    writeU32Le(hdr + 24, (uint32_t)audio->sampleRate);
    writeU32Le(hdr + 28, (uint32_t)audio->sampleRate * blockAlign);
    writeU16Le(hdr + 32, blockAlign);
    writeU16Le(hdr + 34, (uint16_t)bitsPerSample);
    memcpy(hdr + 36, "data", 4);
    writeU32Le(hdr + 40, dataBytes);

    if (fwrite(hdr, 1, 44, f) != 44) {
        fclose(f);
        return -3;
    }

    if (bitsPerSample == 32) {
        if (fwrite(audio->samples, sizeof(float), totalSamples, f) != totalSamples) {
            fclose(f);
            return -4;
        }
    } else if (bitsPerSample == 16) {
        uint8_t *buf = (uint8_t *)malloc(totalSamples * 2);
        if (!buf) {
            fclose(f);
            return -5;
        }
        for (size_t i = 0; i < totalSamples; ++i) {
            float x = audio->samples[i];
            if (x > 1.0f) x = 1.0f;
            if (x < -1.0f) x = -1.0f;
            int32_t q = (int32_t)lrintf(x * 32767.0f);
            if (q > 32767) q = 32767;
            if (q < -32768) q = -32768;
            writeU16Le(buf + i * 2, (uint16_t)(int16_t)q);
        }
        size_t wrote = fwrite(buf, 1, totalSamples * 2, f);
        free(buf);
        if (wrote != totalSamples * 2) {
            fclose(f);
            return -4;
        }
    } else {
        uint8_t *buf = (uint8_t *)malloc(totalSamples * 3);
        if (!buf) {
            fclose(f);
            return -5;
        }
        for (size_t i = 0; i < totalSamples; ++i) {
            float x = audio->samples[i];
            if (x > 1.0f) x = 1.0f;
            if (x < -1.0f) x = -1.0f;
            int32_t q = (int32_t)lrintf(x * 8388607.0f);
            if (q > 8388607) q = 8388607;
            if (q < -8388608) q = -8388608;
            buf[i * 3 + 0] = (uint8_t)(q & 0xff);
            buf[i * 3 + 1] = (uint8_t)((q >> 8) & 0xff);
            buf[i * 3 + 2] = (uint8_t)((q >> 16) & 0xff);
        }
        size_t wrote = fwrite(buf, 1, totalSamples * 3, f);
        free(buf);
        if (wrote != totalSamples * 3) {
            fclose(f);
            return -4;
        }
    }

    fclose(f);
    return 0;
}

void freeVoxAudio(voxAudio *audio) {
    if (!audio) return;
    free(audio->samples);
    memset(audio, 0, sizeof(*audio));
}
