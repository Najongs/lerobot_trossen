# Trossen 16D (팔14 + 베이스2) 공개 데이터셋 목록

2026-09-03 조사. HF Hub 전수 검색(597 repo 후보 -> LeRobot 데이터셋 492개 확인) 중
action 16D 이면서 kiroaiseoul/gistailab 소유가 아닌 것만 추린 결과.

기준(우리 실측 데이터 = kiroaiseoul/GIST): 카메라 cam_high/cam_left_wrist/cam_right_wrist,
480x640x3, 30fps, action = [left 7, right 7, x.vel, theta.vel] (베이스가 뒤).

## A. 그대로 사용 가능

39 repos · 1,454 ep · 2,993,928 frames

| repo | robot_type | ep | frames | fps | ver | shape | codec |
| --- | --- | ---: | ---: | ---: | --- | --- | --- |
| `JulienRineau/trossen_folds_v30_256` | trossen_ai_mobile | 601 | 2,393,034 | 30 | v3.0 | [480, 640, 3] | av1 |
| `bkgrf/mobile_ai_transfer_centrifuge_tube_v1` | mobileai_robot | 85 | 134,097 | 30 | v3.0 | [480, 640, 3] | av1 |
| `Po-lien/mobileai-pick-and-place-0728-1426` | mobileai_robot | 102 | 64,700 | 30 | v3.0 | [480, 640, 3] | av1 |
| `TrossenRoboticsCommunity/trossen_ai_mobile_block_transfer` | trossen_ai_mobile | 98 | 56,416 | 30 | v2.1 | [480, 640, 3] | av1 |
| `Po-lien/mobileai-pick-and-place-0514-1950` | mobileai_robot | 50 | 30,192 | 30 | v3.0 | [480, 640, 3] | av1 |
| `TrossenRoboticsCommunity/lerobot_cli_mobile_block_transfer_v2` | trossen_ai_mobile | 48 | 28,479 | 30 | v2.1 | [480, 640, 3] | av1 |
| `TrossenRoboticsCommunity/lerobot_cli_mobile_block_transfer_v3` | trossen_ai_mobile | 48 | 28,479 | 30 | v3.0 | [480, 640, 3] | av1 |
| `TrossenRoboticsCommunity/trossen_ui_mobile_block_transfer_v2` | trossen_ai_mobile | 50 | 27,342 | 30 | v2.1 | [480, 640, 3] | av1 |
| `TrossenRoboticsCommunity/trossen_ui_mobile_block_transfer_v3` | trossen_ai_mobile | 50 | 27,342 | 30 | v3.0 | [480, 640, 3] | av1 |
| `jaimechao/mobileai-pick-and-place-0518` | mobileai_robot | 30 | 22,321 | 30 | v3.0 | [480, 640, 3] | av1 |
| `Po-lien/mobileai-pick-and-place-0507-2017` | mobileai_robot | 20 | 21,809 | 30 | v3.0 | [480, 640, 3] | av1 |
| `hamza-trossen/Mobile-throw-away-water-bottle` | mobileai_robot | 15 | 21,554 | 30 | v3.0 | [480, 640, 3] | av1 |
| `jaimechao/mobileai-pick-and-place_0515` | mobileai_robot | 30 | 19,593 | 30 | v3.0 | [480, 640, 3] | av1 |
| `jaimechao/mobileai-pick-and-place` | mobileai_robot | 30 | 15,411 | 30 | v3.0 | [480, 640, 3] | av1 |
| `Po-lien/mobileai-pick-and-place-0512-2110` | mobileai_robot | 30 | 14,126 | 30 | v3.0 | [480, 640, 3] | av1 |
| `TrossenRoboticsCommunity/mobile-block-transfer-v3` | mobileai_robot | 21 | 12,491 | 30 | v3.0 | [480, 640, 3] | av1 |
| `gerald163642/mobileaiteast` | mobileai_robot | 20 | 11,057 | 30 | v3.0 | [480, 640, 3] | av1 |
| `Po-lien/mobileai-pick-and-place-0506-2113` | mobileai_robot | 10 | 10,716 | 30 | v3.0 | [480, 640, 3] | av1 |
| `gerald163642/tape_pick_mobileai` | mobileai_robot | 20 | 9,246 | 30 | v3.0 | [480, 640, 3] | av1 |
| `bkgrf/mobile_ai_test_centrifuge_tube` | mobileai_robot | 3 | 5,387 | 30 | v3.0 | [480, 640, 3] | av1 |
| `tegara/trossen_ai_mobile_test012cui` | trossen_ai_mobile | 10 | 3,953 | 30 | v2.1 | [480, 640, 3] | av1 |
| `tegara/trossen_ai_mobile_test014cui` | trossen_ai_mobile | 10 | 3,946 | 30 | v2.1 | [480, 640, 3] | av1 |
| `tegara/trossen_ai_mobile_test016gui` | trossen_ai_mobile | 10 | 3,689 | 30 | v2.1 | [480, 640, 3] | av1 |
| `tegara/trossen_ai_mobile_test020gui` | trossen_ai_mobile | 10 | 3,669 | 30 | v2.1 | [480, 640, 3] | av1 |
| `tegara/eval_act_trossen_ai_mobile_test020gui` | trossen_ai_mobile | 10 | 3,186 | 30 | v2.1 | [480, 640, 3] | av1 |
| `tegara/eval_act_trossen_ai_mobile_test014cui` | trossen_ai_mobile | 10 | 3,149 | 30 | v2.1 | [480, 640, 3] | av1 |
| `mrrl-emcnei/mobileai-dataset-name_20260714_152720` | mobileai_robot | 7 | 2,816 | 30 | v3.0 | [480, 640, 3] | av1 |
| `tegara/trossen_ai_mobile_test017gui` | trossen_ai_mobile | 7 | 2,593 | 30 | v2.1 | [480, 640, 3] | av1 |
| `Po-lien/mobileai-pick-and-place-0506-2012` | mobileai_robot | 2 | 2,345 | 30 | v3.0 | [480, 640, 3] | av1 |
| `Po-lien/mobileai-pick-and-place3` | mobileai_robot | 1 | 1,781 | 30 | v3.0 | [480, 640, 3] | av1 |
| `stevenworkspace/mobileai-pick-and-place` | mobileai_robot | 2 | 1,776 | 30 | v3.0 | [480, 640, 3] | av1 |
| `Po-lien/mobileai-pick-and-place-0506-1945` | mobileai_robot | 1 | 1,764 | 30 | v3.0 | [480, 640, 3] | av1 |
| `tegara/trossen_ai_mobile_test015gui` | trossen_ai_mobile | 4 | 1,501 | 30 | v2.1 | [480, 640, 3] | av1 |
| `tegara/trossen_ai_mobile_test019gui` | trossen_ai_mobile | 3 | 1,088 | 30 | v2.1 | [480, 640, 3] | av1 |
| `mrrl-emcnei/mobileai-dataset-name_20260714_152720_20260804_104127` | mobileai_robot | 2 | 1,053 | 30 | v3.0 | [480, 640, 3] | av1 |
| `mrrl-emcnei/mobileai-dataset-name-depth_20260804_122911` | mobileai_robot | 1 | 900 | 30 | v3.0 | [480, 640, 3] | av1 |
| `tegara/trossen_ai_mobile_test018gui` | trossen_ai_mobile | 2 | 740 | 30 | v2.1 | [480, 640, 3] | av1 |
| `mrrl-emcnei/mobileai-dataset-name_20260714_152720_20260803_162627` | mobileai_robot | 1 | 187 | 30 | v3.0 | [480, 640, 3] | av1 |
| `alibasalam/eval_act_trossen_ai_mobile_block_transfer` | trossen_ai_mobile | 0 | 0 | 30 | v2.1 | [480, 640, 3] | - |

## B1. 열 순서만 회전 필요 (베이스가 앞 -> 뒤로)

28 repos · 560 ep · 536,835 frames

| repo | robot_type | ep | frames | fps | ver | shape | codec |
| --- | --- | ---: | ---: | ---: | --- | --- | --- |
| `mrrl-emcnei/trossen_ai_mobile_bimanualPnH` | trossen_ai_mobile | 100 | 141,136 | 30 | v2.1 | [480, 640, 3] | av1 |
| `mrrl-emcnei/trossen_ai_mobile_handoff` | trossen_ai_mobile | 100 | 119,354 | 30 | v2.1 | [480, 640, 3] | av1 |
| `mrrl-emcnei/trossen_ai_mobile_cupstack` | trossen_ai_mobile | 63 | 64,494 | 30 | v2.1 | [480, 640, 3] | av1 |
| `mrrl-emcnei/trossen_openwipes` | trossen_ai_mobile | 15 | 36,139 | 30 | v2.1 | [480, 640, 3] | av1 |
| `mrrl-emcnei/trossen_mojo_pnp_objlib` | trossen_ai_mobile | 50 | 35,898 | 30 | v2.1 | [480, 640, 3] | av1 |
| `mrrl-emcnei/trossen_PnPcube` | trossen_ai_mobile | 50 | 32,403 | 30 | v2.1 | [480, 640, 3] | av1 |
| `TrossenRoboticsCommunity/trossen_ai_mobile_lego` | trossen_ai_mobile | 52 | 29,641 | 30 | v2.1 | [480, 640, 3] | av1 |
| `mrrl-emcnei/trossen_stupidtest` | trossen_ai_mobile | 3 | 14,238 | 30 | v2.1 | [480, 640, 3] | av1 |
| `mrrl-emcnei/trossen_PnPcube01` | trossen_ai_mobile | 25 | 12,994 | 30 | v2.1 | [480, 640, 3] | av1 |
| `mrrl-emcnei/trossen_PnPblock02` | trossen_ai_mobile | 10 | 9,656 | 30 | v2.1 | [480, 640, 3] | av1 |
| `mrrl-emcnei/trossen_indopenwipes` | trossen_ai_mobile | 3 | 6,567 | 30 | v2.1 | [480, 640, 3] | av1 |
| `mrrl-emcnei/trossen_dataset0` | trossen_ai_mobile | 10 | 4,502 | 30 | v2.1 | [480, 640, 3] | av1 |
| `mrrl-emcnei/trossen_ai_mobile_test_05` | trossen_ai_mobile | 5 | 3,523 | 30 | v2.1 | [480, 640, 3] | av1 |
| `mrrl-emcnei/trossen_ai_mobile_trial3` | trossen_ai_mobile | 4 | 3,470 | 30 | v2.1 | [480, 640, 3] | av1 |
| `tegara/trossen_ai_mobile_ope20` | trossen_ai_mobile | 10 | 3,454 | 30 | v2.1 | [480, 640, 3] | av1 |
| `mrrl-emcnei/eval_act_trossen_mojo_pnp_objlib` | trossen_ai_mobile | 5 | 2,904 | 30 | v2.1 | [480, 640, 3] | av1 |
| `tegara/trossen_ai_mobile_ope30` | trossen_ai_mobile | 10 | 2,489 | 30 | v2.1 | [480, 640, 3] | av1 |
| `mrrl-emcnei/trossen_ai_mobile_trial4` | trossen_ai_mobile | 2 | 1,790 | 30 | v2.1 | [480, 640, 3] | av1 |
| `bkgrf/trossen_ai_mobile_test2` | trossen_ai_mobile | 2 | 1,788 | 30 | v2.1 | [480, 640, 3] | av1 |
| `bkgrf/trossen_ai_mobile_test` | trossen_ai_mobile | 2 | 1,781 | 30 | v2.1 | [480, 640, 3] | av1 |
| `mrrl-emcnei/trossen_ai_mojo_test` | trossen_ai_mobile | 2 | 1,579 | 30 | v2.1 | [480, 640, 3] | av1 |
| `mrrl-emcnei/trossen_simpletest1` | trossen_ai_mobile | 2 | 1,492 | 30 | v2.1 | [480, 640, 3] | av1 |
| `Qipei/trossen_ai_mobile_debugging_test5` | trossen_ai_mobile | 2 | 1,194 | 30 | v2.1 | [480, 640, 3] | av1 |
| `tegara/eval_act_trossen_ai_mobile_ope20` | trossen_ai_mobile | 10 | 1,143 | 30 | v2.1 | [480, 640, 3] | av1 |
| `tegara/eval_act_trossen_ai_mobile_ope10` | trossen_ai_mobile | 10 | 1,140 | 30 | v2.1 | [480, 640, 3] | av1 |
| `tegara/eval_act_trossen_ai_mobile_ope40` | trossen_ai_mobile | 10 | 1,117 | 30 | v2.1 | [480, 640, 3] | av1 |
| `HoomanMazin/trossen_ai_mobile_test` | trossen_ai_mobile | 1 | 890 | 30 | v2.1 | [480, 640, 3] | av1 |
| `mrrl-emcnei/trossen_ai_mobile_test_mojo` | trossen_ai_mobile | 2 | 59 | 30 | v2.1 | [480, 640, 3] | av1 |

## B2. fps 다름 (50Hz)

8 repos · 11 ep · 21,365 frames

| repo | robot_type | ep | frames | fps | ver | shape | codec |
| --- | --- | ---: | ---: | ---: | --- | --- | --- |
| `Qipei/trossen_ai_mobile_debugging_test6` | trossen_ai_mobile | 2 | 4,429 | 50 | v2.1 | [480, 640, 3] | av1 |
| `Qipei/trossen_ai_mobile_debugging_test1` | trossen_ai_mobile | 2 | 4,418 | 50 | v2.1 | [480, 640, 3] | av1 |
| `Qipei/trossen_ai_mobile_debugging_test11` | trossen_ai_mobile | 1 | 2,613 | 50 | v2.1 | [480, 640, 3] | av1 |
| `Qipei/trossen_ai_mobile_debugging_test_with_configure` | trossen_ai_mobile | 1 | 2,580 | 50 | v2.1 | [480, 640, 3] | av1 |
| `Qipei/trossen_ai_mobile_debugging_test_with_configure_4` | trossen_ai_mobile | 1 | 2,203 | 50 | v2.1 | [480, 640, 3] | av1 |
| `Qipei/trossen_ai_mobile_debugging_test_with_configure_3` | trossen_ai_mobile | 1 | 2,153 | 50 | v2.1 | [480, 640, 3] | av1 |
| `ViaCatalyst/mobile-aloha-cabinet-episode0-lerobot-v3` | Mobile ALOHA | 1 | 1,500 | 50 | v3.0 | [480, 640, 3] | h264 |
| `Qipei/trossen_ai_mobile_debugging_test2` | trossen_ai_mobile | 2 | 1,469 | 50 | v2.1 | [480, 640, 3] | av1 |

## C. 카메라/해상도 다름

4 repos · 757 ep · 758,253 frames

| repo | robot_type | ep | frames | fps | ver | shape | codec |
| --- | --- | ---: | ---: | ---: | --- | --- | --- |
| `s-choi/mobile_aloha_lerobot_3.0` | aloha | 278 | 470,000 | 50 | v3.0 | [256, 256, 3] | av1 |
| `imumtozee/aloha_mobile_put_egg_close_box` | mobile_aloha | 202 | 148,600 | 50 | v2.0 | - | - |
| `imumtozee/aloha_mobile_uncap_pen_all` | mobile_aloha | 276 | 139,000 | 50 | v2.0 | - | - |
| `mrrl-emcnei/mobileai-dataset-name-depth_20260804_140358` | mobileai_robot | 1 | 653 | 30 | v3.0 | [480, 640, 1] | av1,hevc |
