부분 결과: 27/56 클립

# Evaluation Report: e1b_flash38_v2_high_hint_dev

- **Timestamp**: 20261008_041130
- **Model**: `gemini-3.8-flash`
- **Dataset MD5**: `1a33ca41a192bdf65d7f4035acfbe476`
- **Processed Clips**: 27 / 56
- **Evaluated Clips (Success)**: 25
- **Error Clips**: 2
- **Error Clip IDs**: 20230222_중앙선주황색이중실선위반_0000000020, 20230222_일반도로진로변경위반_0000000013
- **API Calls Made**: 17
- **Total HTTP Requests**: 17
- **HTTP Status Codes**: `{"503": 10, "200": 6, "429": 1}`
- **Deletion Failures**: 0
- **Actual Processing Order**: 20230222_중앙선주황색실선위반_0000000012, 20230222_중앙선주황색실선위반_0000000013, 20230222_중앙선주황색실선위반_0000000014, 20230222_중앙선주황색실선위반_0000000016, 20230222_중앙선주황색실선위반_0000000018, 20230222_중앙선주황색실선위반_0000000019, 20230222_중앙선주황색이중실선위반_0000000013, 20230222_중앙선주황색이중실선위반_0000000015, 20230222_중앙선주황색이중실선위반_0000000017, 20230222_중앙선주황색이중실선위반_0000000018, 20230222_중앙선주황색이중실선위반_0000000019, 20230222_중앙선주황색이중실선위반_0000000020, 20230222_일반도로진로변경위반_0000000013, 20230222_일반도로진로변경위반_0000000014, 20230222_일반도로진로변경위반_0000000016, 20230222_일반도로진로변경위반_0000000017, 20230222_일반도로진로변경위반_0000000018, 20230222_일반도로진로변경위반_0000000019, 20230222_터널내진로변경위반_0000000008, 20230222_터널내진로변경위반_0000000010, 20230222_터널내진로변경위반_0000000011, 20230222_터널내진로변경위반_0000000013, 20230222_터널내진로변경위반_0000000014, 20230222_터널내진로변경위반_0000000016, 20230222_터널내진로변경위반_0000000017, 20230222_터널내진로변경위반_0000000019, 20230222_터널내진로변경위반_0000000020, 20230222_일반도로진로변경위반_0000000013__neg
- **Stop Reason**: Daily rate limit 429 hit

## Aggregated Metrics

| Metric | Value |
| --- | --- |
| Precision | 1.0000 |
| Recall | 0.4400 |
| F1 Score | 0.6111 |
| Strict F1 (Box IoU >= 0.3) | 0.6111 (TP: 11, FN: 14, TN: 0, FP: 0) |
| Temporal IoU (All Pos) | 0.2027 |
| Temporal IoU (TP Only) | 0.4607 |
| Temporal IoU Upper Bound (1s) | 0.9515 |
| Start Time Error (Mean) | 1.491s |
| End Time Error (Mean) | -1.545s |
| Latency p50 / p95 | 56.70s / 126.45s |
| Total Tokens (Input / Output) | 296806 (271745 / 3962) |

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
| 터널 | 0.2000 |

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
| `20230222_중앙선주황색이중실선위반_0000000015` | TP | center_line | center_line | 0.4237 | True |
| `20230222_중앙선주황색이중실선위반_0000000017` | TP | center_line | center_line | 0.8500 | True |
| `20230222_중앙선주황색이중실선위반_0000000018` | TP | center_line | center_line | 0.3462 | True |
| `20230222_중앙선주황색이중실선위반_0000000019` | TP | center_line | center_line | 0.3103 | True |
| `20230222_중앙선주황색이중실선위반_0000000020` | ERROR | center_line | error | 0.0000 | False |
| `20230222_일반도로진로변경위반_0000000013` | ERROR | lane_change | error | 0.0000 | False |
| `20230222_일반도로진로변경위반_0000000014` | FN | lane_change | none | 0.0000 | True |
| `20230222_일반도로진로변경위반_0000000016` | TP | lane_change | lane_change | 0.5000 | True |
| `20230222_일반도로진로변경위반_0000000017` | FN | lane_change | none | 0.0000 | True |
| `20230222_일반도로진로변경위반_0000000018` | TP | lane_change | lane_change | 0.2857 | True |
| `20230222_일반도로진로변경위반_0000000019` | FN | lane_change | none | 0.0000 | True |
| `20230222_터널내진로변경위반_0000000008` | FN | lane_change | none | 0.0000 | True |
| `20230222_터널내진로변경위반_0000000010` | TP | lane_change | lane_change | 0.4286 | True |
| `20230222_터널내진로변경위반_0000000011` | FN | lane_change | none | 0.0000 | False |
| `20230222_터널내진로변경위반_0000000013` | FN | lane_change | none | 0.0000 | False |
| `20230222_터널내진로변경위반_0000000014` | FN | lane_change | none | 0.0000 | False |
| `20230222_터널내진로변경위반_0000000016` | FN | lane_change | none | 0.0000 | True |
| `20230222_터널내진로변경위반_0000000017` | FN | lane_change | none | 0.0000 | False |
| `20230222_터널내진로변경위반_0000000019` | FN | lane_change | none | 0.0000 | False |
| `20230222_터널내진로변경위반_0000000020` | FN | lane_change | none | 0.0000 | False |

## Box Evaluation Note

- **Box IoU**: 정답 바운딩 박스와의 IoU >= 0.3 조건을 적용한 strict 지표를 계산하였습니다.
