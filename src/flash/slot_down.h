#pragma once

// The tunable fallback reads linear INT4 with FP16 scales, not W8 records.
template<class Launch>
inline bool slot_down_record(int wf, Launch launch) {
#if defined(QE_Q35) || defined(QE_FLASH_WF)
    if (!wf) return false;
    if (wf == 4) launch.template operator()<4>();
    else if (wf == 5) launch.template operator()<5>();
    else launch.template operator()<1>();
    return true;
#else
    return false;
#endif
}

inline const char* slot_down_label(int wf, bool int8) {
    return wf == 4 ? "INT6" : wf == 5 ? "kf" : wf == 1 && int8 ? "INT8" : "NF4";
}
