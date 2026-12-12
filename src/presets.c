#include "vox.h"

#include <string.h>

int loadVoxPreset(const char *name, voxPreset *out) {
    memset(out, 0, sizeof(*out));

    if (!name || strcmp(name, "studioBroadcast") == 0) {
        strcpy(out->name, "studioBroadcast");
        out->preTrimDb = -2.0f;
        out->preHighPassHz = 70.0f;
        out->highPassHz = 85.0f;
        out->lowPassHz = 12500.0f;
        out->warmFreqHz = 175.0f;
        out->warmQ = 1.0f;
        out->warmGainDb = 1.4f;
        out->mudFreqHz = 360.0f;
        out->mudQ = 1.4f;
        out->mudGainDb = -2.2f;
        out->presenceFreqHz = 2700.0f;
        out->presenceQ = 1.1f;
        out->presenceGainDb = 1.4f;
        out->deessRatio = 3.0f;
        out->deessThreshDb = -10.0f;
        out->deessMaxCutDb = 6.5f;
        out->compThreshDb = -21.0f;
        out->compRatio = 2.2f;
        out->compAttackMs = 10.0f;
        out->compReleaseMs = 160.0f;
        out->compKneeDb = 8.0f;
        out->compMakeupDb = 1.0f;
        out->levelFrameMs = 180.0f;
        out->levelMaxGain = 2.4f;
        out->levelTargetRms = 0.22f;
        out->levelSilenceThresh = 0.022f;
        out->targetLufs = -16.0f;
        out->truePeakCeilingDb = -1.5f;
        out->comfortFloorDb = -74.0f;
        out->autoNotch = 1;
        return 0;
    }

    if (strcmp(name, "cleanNatural") == 0) {
        strcpy(out->name, "cleanNatural");
        out->preTrimDb = -2.0f;
        out->preHighPassHz = 70.0f;
        out->highPassHz = 90.0f;
        out->lowPassHz = 10500.0f;
        out->warmFreqHz = 190.0f;
        out->warmQ = 1.0f;
        out->warmGainDb = 1.2f;
        out->mudFreqHz = 360.0f;
        out->mudQ = 1.4f;
        out->mudGainDb = -1.0f;
        out->presenceFreqHz = 2400.0f;
        out->presenceQ = 1.2f;
        out->presenceGainDb = 0.8f;
        out->deessRatio = 2.5f;
        out->deessThreshDb = -9.0f;
        out->deessMaxCutDb = 5.0f;
        out->compThreshDb = -20.0f;
        out->compRatio = 2.0f;
        out->compAttackMs = 12.0f;
        out->compReleaseMs = 180.0f;
        out->compKneeDb = 8.0f;
        out->compMakeupDb = 1.0f;
        out->levelFrameMs = 220.0f;
        out->levelMaxGain = 2.3f;
        out->levelTargetRms = 0.22f;
        out->levelSilenceThresh = 0.024f;
        out->targetLufs = -16.0f;
        out->truePeakCeilingDb = -1.5f;
        out->comfortFloorDb = -140.0f;
        out->autoNotch = 0;
        return 0;
    }

    if (strcmp(name, "softAmbient") == 0) {
        strcpy(out->name, "softAmbient");
        out->preTrimDb = -2.0f;
        out->preHighPassHz = 70.0f;
        out->highPassHz = 75.0f;
        out->lowPassHz = 12000.0f;
        out->warmFreqHz = 180.0f;
        out->warmQ = 1.0f;
        out->warmGainDb = 1.3f;
        out->mudFreqHz = 360.0f;
        out->mudQ = 1.4f;
        out->mudGainDb = 0.0f;
        out->presenceFreqHz = 2800.0f;
        out->presenceQ = 1.1f;
        out->presenceGainDb = 1.2f;
        out->deessRatio = 2.0f;
        out->deessThreshDb = -8.0f;
        out->deessMaxCutDb = 3.5f;
        out->compThreshDb = -18.0f;
        out->compRatio = 1.5f;
        out->compAttackMs = 16.0f;
        out->compReleaseMs = 220.0f;
        out->compKneeDb = 8.0f;
        out->compMakeupDb = 0.5f;
        out->levelFrameMs = 350.0f;
        out->levelMaxGain = 2.6f;
        out->levelTargetRms = 0.22f;
        out->levelSilenceThresh = 0.015f;
        out->targetLufs = -16.0f;
        out->truePeakCeilingDb = -1.5f;
        out->comfortFloorDb = -66.0f;
        out->autoNotch = 0;
        return 0;
    }

    return -1;
}
