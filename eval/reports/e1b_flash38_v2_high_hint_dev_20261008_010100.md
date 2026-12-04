부분 결과: 17/56 클립

# Evaluation Report: e1b_flash38_v2_high_hint_dev

- **Timestamp**: 20261008_010100
- **Model**: `gemini-3.8-flash`
- **Dataset MD5**: `1a33ca41a192bdf65d7f4035acfbe476`
- **Processed Clips**: 17 / 56
- **Evaluated Clips (Success)**: 12
- **Error Clips**: 5
- **Error Clip IDs**: 20230222_중앙선주황색이중실선위반_0000000015, 20230222_중앙선주황색이중실선위반_0000000020, 20230222_일반도로진로변경위반_0000000013, 20230222_일반도로진로변경위반_0000000014, 20230222_일반도로진로변경위반_0000000017
- **API Calls Made**: 21
- **Total HTTP Requests**: 21
- **HTTP Status Codes**: `{"503": 16, "200": 4}`
- **Deletion Failures**: 0
- **Actual Processing Order**: 20230222_중앙선주황색실선위반_0000000012, 20230222_중앙선주황색실선위반_0000000013, 20230222_중앙선주황색실선위반_0000000014, 20230222_중앙선주황색실선위반_0000000016, 20230222_중앙선주황색실선위반_0000000018, 20230222_중앙선주황색실선위반_0000000019, 20230222_중앙선주황색이중실선위반_0000000013, 20230222_중앙선주황색이중실선위반_0000000015, 20230222_중앙선주황색이중실선위반_0000000017, 20230222_중앙선주황색이중실선위반_0000000018, 20230222_중앙선주황색이중실선위반_0000000019, 20230222_중앙선주황색이중실선위반_0000000020, 20230222_일반도로진로변경위반_0000000013, 20230222_일반도로진로변경위반_0000000014, 20230222_일반도로진로변경위반_0000000016, 20230222_일반도로진로변경위반_0000000017, 20230222_일반도로진로변경위반_0000000018
- **Stop Reason**: max_requests cap (20) reached

## Aggregated Metrics

| Metric | Value |
| --- | --- |
| Precision | 1.0000 |
| Recall | 0.7500 |
| F1 Score | 0.8571 |
| Strict F1 (Box IoU >= 0.3) | 0.8571 (TP: 9, FN: 3, TN: 0, FP: 0) |
| Temporal IoU (All Pos) | 0.3512 |
| Temporal IoU (TP Only) | 0.4683 |
| Temporal IoU Upper Bound (1s) | 0.9427 |
| Start Time Error (Mean) | 1.044s |
| End Time Error (Mean) | -1.822s |
| Latency p50 / p95 | 69.58s / 127.90s |
| Total Tokens (Input / Output) | 189684 (174300 / 2614) |

## False Positive Rate by Negative Subtype

| Negative Subtype | FPR |
| --- | --- |
| same_scene | N/A |
| natural | N/A |
| other_category | N/A |

## F1 Breakdown by Road Type

| Road Type | F1 |
| --- | --- |
| 일반도로 | 0.8571 |

## Clip Details

| Clip ID | Decision | GT Type | Pred Type | IoU | Cached |
| --- | --- | --- | --- | --- | --- |
| `20230222_중앙선주황색실선위반_0000000012` | TP | center_line | center_line | 0.3750 | True |
| `20230222_중앙선주황색실선위반_0000000013` | FN | center_line | none | 0.0000 | True |
| `20230222_중앙선주황색실선위반_0000000014` | TP | center_line | center_line | 0.5902 | True |
| `20230222_중앙선주황색실선위반_0000000016` | TP | center_line | center_line | 0.6545 | True |
| `20230222_중앙선주황색실선위반_0000000018` | FN | center_line | none | 0.0000 | True |
| `20230222_중앙선주황색실선위반_0000000019` | TP | center_line | center_line | 0.3030 | True |
| `20230222_중앙선주황색이중실선위반_0000000013` | FN | center_line | none | 0.0000 | True |
| `20230222_중앙선주황색이중실선위반_0000000015` | ERROR | center_line | error | 0.0000 | False |
| `20230222_중앙선주황색이중실선위반_0000000017` | TP | center_line | center_line | 0.8500 | True |
| `20230222_중앙선주황색이중실선위반_0000000018` | TP | center_line | center_line | 0.3462 | False |
| `20230222_중앙선주황색이중실선위반_0000000019` | TP | center_line | center_line | 0.3103 | False |
| `20230222_중앙선주황색이중실선위반_0000000020` | ERROR | center_line | error | 0.0000 | False |
| `20230222_일반도로진로변경위반_0000000013` | ERROR | lane_change | error | 0.0000 | False |
| `20230222_일반도로진로변경위반_0000000014` | ERROR | lane_change | error | 0.0000 | False |
| `20230222_일반도로진로변경위반_0000000016` | TP | lane_change | lane_change | 0.5000 | False |
| `20230222_일반도로진로변경위반_0000000017` | ERROR | lane_change | error | 0.0000 | False |
| `20230222_일반도로진로변경위반_0000000018` | TP | lane_change | lane_change | 0.2857 | False |

## Box Evaluation Note

- **Box IoU**: 정답 바운딩 박스와의 IoU >= 0.3 조건을 적용한 strict 지표를 계산하였습니다.
