부분 결과: 9/56 클립

# Evaluation Report: e1b_flash38_v2_high_hint_dev

- **Timestamp**: 20261008_003002
- **Model**: `gemini-3.8-flash`
- **Dataset MD5**: `1a33ca41a192bdf65d7f4035acfbe476`
- **Processed Clips**: 9 / 56
- **Evaluated Clips (Success)**: 8
- **Error Clips**: 1
- **Error Clip IDs**: 20230222_중앙선주황색이중실선위반_0000000015
- **API Calls Made**: 17
- **Total HTTP Requests**: 17
- **HTTP Status Codes**: `{"200": 8, "503": 8, "429": 1}`
- **Deletion Failures**: 0
- **Actual Processing Order**: 20230222_중앙선주황색실선위반_0000000012, 20230222_중앙선주황색실선위반_0000000013, 20230222_중앙선주황색실선위반_0000000014, 20230222_중앙선주황색실선위반_0000000016, 20230222_중앙선주황색실선위반_0000000018, 20230222_중앙선주황색실선위반_0000000019, 20230222_중앙선주황색이중실선위반_0000000013, 20230222_중앙선주황색이중실선위반_0000000015, 20230222_중앙선주황색이중실선위반_0000000017, 20230222_중앙선주황색이중실선위반_0000000018
- **Stop Reason**: Daily rate limit 429 hit

## Aggregated Metrics

| Metric | Value |
| --- | --- |
| Precision | 1.0000 |
| Recall | 0.6250 |
| F1 Score | 0.7692 |
| Strict F1 (Box IoU >= 0.3) | 0.7692 (TP: 5, FN: 3, TN: 0, FP: 0) |
| Temporal IoU (All Pos) | 0.3466 |
| Temporal IoU (TP Only) | 0.5545 |
| Temporal IoU Upper Bound (1s) | 0.9377 |
| Start Time Error (Mean) | 0.280s |
| End Time Error (Mean) | -2.720s |
| Latency p50 / p95 | 58.58s / 146.58s |
| Total Tokens (Input / Output) | 118612 (108376 / 1529) |

## False Positive Rate by Negative Subtype

| Negative Subtype | FPR |
| --- | --- |
| same_scene | N/A |
| natural | N/A |
| other_category | N/A |

## F1 Breakdown by Road Type

| Road Type | F1 |
| --- | --- |
| 일반도로 | 0.7692 |

## Clip Details

| Clip ID | Decision | GT Type | Pred Type | IoU | Cached |
| --- | --- | --- | --- | --- | --- |
| `20230222_중앙선주황색실선위반_0000000012` | TP | center_line | center_line | 0.3750 | False |
| `20230222_중앙선주황색실선위반_0000000013` | FN | center_line | none | 0.0000 | False |
| `20230222_중앙선주황색실선위반_0000000014` | TP | center_line | center_line | 0.5902 | False |
| `20230222_중앙선주황색실선위반_0000000016` | TP | center_line | center_line | 0.6545 | False |
| `20230222_중앙선주황색실선위반_0000000018` | FN | center_line | none | 0.0000 | False |
| `20230222_중앙선주황색실선위반_0000000019` | TP | center_line | center_line | 0.3030 | False |
| `20230222_중앙선주황색이중실선위반_0000000013` | FN | center_line | none | 0.0000 | False |
| `20230222_중앙선주황색이중실선위반_0000000015` | ERROR | center_line | error | 0.0000 | False |
| `20230222_중앙선주황색이중실선위반_0000000017` | TP | center_line | center_line | 0.8500 | False |

## Box Evaluation Note

- **Box IoU**: 정답 바운딩 박스와의 IoU >= 0.3 조건을 적용한 strict 지표를 계산하였습니다.
