#!/usr/bin/env python
"""Train a LeRobot policy on many datasets at once, without merging them on disk.

lerobot 0.4.1 refuses a list of ``repo_id`` (``factory.py:113``), so the usual route is
``aggregate_datasets`` -- which copies every frame to a new location. That costs a second
full copy of the data and forces every source to share one video codec, because
``concatenate_video_files`` stream-copies. With ~50 GB of sources and 48 GB free that is
not an option, and our sources are a mix of h264 (GIST) and av1 (kiro, community).

This wrapper concatenates the datasets in memory instead. Each ``LeRobotDataset`` decodes
its own videos, so codecs may differ freely and nothing is copied. It swaps out
``lerobot_train.make_dataset``, which is resolved as a module attribute at call time, so
the training code itself is untouched -- same trick as ``train_weighted.py``.

Two per-dataset knobs live in the manifest:

``action_perm``
    Column order fix. Our data (GIST/kiro) and ``gym_trossen_ai`` both use
    ``[left 7, right 7, x.vel, theta.vel]``, but the ``trossen_ai_mobile`` datasets on the
    hub put the base first: ``[linear_vel, angular_vel, left 7, right 7]``. Both are 16-D,
    so mixing them silently trains garbage. Pass ``"base_first"`` to reorder such a
    dataset on the fly (both the samples and its stats).

``episodes``
    Which episodes to keep. Note that ``LeRobotDataset(episodes=...)`` does NOT do this in
    lerobot 0.4.1 -- it only narrows which files get *downloaded* (``load_hf_dataset`` reads
    every parquet under ``data/`` regardless), so a local dataset is never filtered and
    ``num_frames`` stays at the full count. The selection is applied here instead, over both
    the sampled frames and the normalization stats.

``state_select``
    Column selection for ``observation.state`` when a dataset carries a superset. E.g.
    ``JulienRineau/trossen_folds_v30_256`` stores 55 dims (odometry, EE poses, relative
    frames) around the 16 we use; ``[0..13, 17, 18]`` picks out the arms and the base
    velocities in our order.

``resize_images``
    Handled automatically: a dataset whose decoded frames differ from the reference
    resolution is resized to match, otherwise the batch cannot be collated. Needed because
    ``info.json`` is not always truthful -- ``JulienRineau/trossen_folds_v30_256`` declares
    480x640 but decodes 256x256.

``scale``
    Per-dimension multiplier applied after the column selection, for datasets that record a
    channel in a different unit. Eight datasets (``mrrl-emcnei/*`` and
    ``trossen_ai_mobile_lego``) log the *left* gripper as a joint angle in radians (0..2.97)
    while every other dataset -- and their own right gripper -- logs carriage travel in
    metres (0..0.041). Pooled without a fix, the shared std for that channel comes out 66x
    too large and the left-gripper signal is squashed for 88% of the corpus.

``tolerance_s``
    Per-dataset timestamp tolerance for video decoding. lerobot defaults to 1e-4 s, which
    some hub datasets violate: their consolidated video files drift by exactly one frame
    period against the recorded timestamps, and the decoder aborts the whole batch. Raising
    it to just over ``1/fps`` accepts the nearest frame, so the image can be at most one
    frame (33 ms at 30 fps) away from its state/action. Set it only where needed.

``task`` / ``task_aliases``
    What language instruction this dataset's frames carry. The corpus records the same
    physical stage under different wording -- GIST says "Move from the start point to face
    the tube rack" where kiro says "Move to the tube rack", and 8 of the 10 shared stages
    disagree (GIST's own task8 disagrees between its two variants). A language-conditioned
    policy treats those as different tasks, which splits the data per instruction and leaves
    deployment guessing which string the model was trained on.

    ``task`` pins one canonical string for the dataset. ``task_aliases`` gives a list and one
    is drawn per sample, so the policy learns the phrasings are interchangeable -- more
    useful for a foundation model, at the cost of some variance. Set neither to keep whatever
    the dataset recorded.

``weight``
    Relative share of sampled frames.

``trim_idle`` / ``pad_hold`` / ``progress``
    재학습용 데이터 플래그 셋 세 개 (계획 §1.1, docs §91~93). 11항목 **전부 같은 값**이어야
    하고 ``action_perm``/``state_select``/``scale`` 와는 함께 쓸 수 없다 -- 세 플래그는
    ``motion_bounds`` 가 정의하는 「원 열 기준」 라벨(팔 12관절 = ``ARM``, 베이스 =
    ``action[14:16]``)에 기대기 때문에, 열을 섞으면 라벨이 조용히 어긋난다. 플래그가 하나도
    없으면 이 파일의 동작은 플래그 도입 전과 완전히 같다.

    - ``trim_idle``: 에피소드 앞쪽 정지 구간을 뺀다. 시연은 녹화 시작 뒤 1.8~2.7초 정지하는데
      (§91) 그 프레임들이 「시작 장면 → 정지」 를 가르쳐, 실기에서 시작 관측이 조금 어긋나면
      모델이 출발하지 않는다(P2). 남기는 구간은 ``[max(from, t_on − TRIM_LEAD), to)`` --
      출발 직전 ``TRIM_LEAD`` 프레임은 「곧 출발한다」 를 배우도록 일부러 남긴다.
      ``motion_bounds`` 가 동작을 못 찾은 에피소드(시연이 아닌 것)는 표에서 드롭된다.
    - ``pad_hold``: ``action_is_pad`` 를 all-False 로 바꿔 **패딩 스텝도 손실에 넣는다**.
      lerobot 은 에피소드 끝을 넘는 청크 인덱스를 ``ep_end-1`` 로 클램프하므로
      (``lerobot_dataset.py:911-925``) 값은 이미 마지막 action 의 복제다 -- 마스크만 풀면
      「끝에 도달했으면 머물러라」 가 감독된다. 지금은 그 스텝이 무감독이라 M1 이 시연 끝
      장면에서 멈추지 않는다(§93). **키는 지우지 않는다** -- 손실(``modeling_act.py:143``)과
      VAE 인코더 마스크(``:427``)가 키로 색인한다.
    - ``progress``: action 에 17번째 칸 ``p ∈ [0,1]`` 을 붙인다. ``p`` 는 출발 시각 ``t_on``
      에서 마지막 동작 시각 ``t_last`` 까지의 시간 비율이라 단계 완료 신호로 쓸 수 있다(§93 C).
      청크의 패딩 칸은 ``to-1 ≥ t_last`` 라 자동으로 1 이 된다. action 이 17D 가 되므로 정책
      출력도 17 이 되고(``factory.py:390-406`` 이 ``meta.info`` 에서 잡는다), 하류 도구는
      ``chunk[:, :16]`` 으로 자른다. 항목별 ``progress_start`` (0 ≤ v < 1, 기본 0) 가 있으면
      ``p = progress_start + (1 − progress_start)·raw_p`` -- 한 repo 안에 「단계 전체」 와
      「단계 뒷부분만」 녹화가 섞여 있을 때 같은 장면이 두 라벨을 갖는 충돌을 막는다.
      그때는 같은 repo/root 를 ``episodes`` 로 나눠 **두 항목**으로 넣으면 된다.

``env_stage_token``
    2라운드 레시피 (docs §94.7). 단계 원핫을 **state 뒤 K 칸에 더해** ACT 인코더의 별도
    토큰으로 한 번 더 넣는다 -- ``observation.environment_state`` (K,) float32. 항목 전부
    같은 값이어야 하고 ``task_onehot`` 이 필요하다.

    1라운드(``trim_idle·pad_hold·progress``)에서 출발 문제는 풀렸지만 원핫 11칸이
    무시돼(§94.6) 장면이 겹치는 경계에서 끝 정지·진행도가 안 된다.
    키가 정확히 ``observation.environment_state`` 면 lerobot 이 ``FeatureType.ENV`` 로 잡고
    (``datasets/utils.py:714``) ACT 가 ``encoder_env_state_input_proj`` 로 인코더 토큰을
    하나 더 만든다(``modeling_act.py:343-345, 464-465``). **모델 코드는 바꾸지 않는다.**

    달라지는 것은 「토큰이 된다」 가 아니라 **투영**이다 -- 원핫을 담은 robot_state 는 이미
    같은 층의 독립 토큰이다(``modeling_act.py:461-462``). 지금 원핫 11칸은 관절값 16칸과
    ``encoder_robot_state_input_proj`` 의 27→512 한 장을 공유하는데, ENV 토큰은 원핫 전용
    ``Linear(11→512)`` 와 전용 pos embed 행을 갖는다. 이것이 §94.6 을 푼다는 것은 아직
    **가설이다** -- 본선 120K 가 판정한다.

    state 의 원핫은 그대로 둔다(27D 유지) -- 배포 쪽 원핫 패치와 폭 검사 호환. ENV 는 ACT 의
    ``normalization_mapping`` 에 없어 정규화가 IDENTITY 다(``normalize_processor.py:305``).
    배포에서는 로봇 패치가 이 키를 **state 원핫과 같은 색인으로** 같이 넣어야 한다.

``image_dropout``
    3라운드 후보 (docs §94.10). **학습 샘플의 일부에서 카메라 영상을 가린다(검게)** -- 모델이
    영상으로 단계를 읽지 못하게 해 state 뒤 원핫·ENV 토큰에서 읽도록 **강제**한다.
    ``{"<image key>": p, ...}`` 또는 ``{"all": p}``. 항목 전부 같은 값이어야 한다.

    2라운드 15K 에서 ENV 토큰만 바꿔도 출력이 거의 안 변했다(``hot/img`` ≈0, §94.8) --
    단계 원핫을 「주는 방법」 을 바꿔도 모델이 영상으로 단계를 읽을 수 있는 동안은 원핫을
    쓸 이유가 없다. 영상을 확률 p 로 지우면 그 샘플에서 단계를 아는 유일한 경로가 원핫이 된다.

    - ``{"observation.images.cam_high": 0.3}``: 그 카메라만, 샘플마다 독립 동전.
    - ``{"all": 0.3}``: **한 번의 동전**으로 세 카메라를 같이 (부분 관측이 아니라 완전 암전).
    - 가리는 방법은 ``torch.zeros_like`` -- dtype·shape 는 그대로다. **정규화 통계는 건드리지
      않는다**: 검은 영상이 정규화되면 음수 상수가 되고, 그것이 의도다 (「영상이 없다」 가
      데이터 분포 안의 한 값이 된다).
    - 난수는 ``self._rng`` (``Random(0)``) -- 플래그가 없으면 **한 번도 뽑지 않으므로**
      이 파일의 동작은 플래그 도입 전과 바이트 단위로 같다.
    - **추론·채점에서는 가리지 않는다** -- 배포 경로는 바뀌지 않는다. 채점 도구는
      ``LeRobotDataset`` 을 직접 만들거나 ``ConcatLeRobotDataset`` 을 위치 인자로만 부르므로
      이 플래그가 새지 않는다(``eval_offline.py:273``).

``state_dropout``
    §94.62 (사용자 10/13). **학습 샘플의 일부에서 팔 12관절 state 를 지운다** -- 모델이
    팔 위치를 state 에서 베끼지 못하게 해 영상에서 읽도록 만든다. ``{"p": 0.3, "dims": "arm"}``.
    항목 전부 같은 값이어야 하고 두 키 모두 필수다 (``dims`` 는 지금 ``"arm"`` 만 -- ``ARM``,
    그리퍼 6·13 과 베이스 14·15 는 그대로).

    - 채움 값은 **집계 정규화 통계의 state mean** 의 그 칸 -- MEAN_STD 정규화 뒤 정확히 0 이 된다
      (「값이 없다」 가 분포 한가운데의 한 값이 된다). 통계는 바꾸지 않는다. 그래서 STATE 가
      MEAN_STD 가 아니면 거부한다.
    - 위치는 ``base_state`` 처리 뒤(14D 녹화도 16D 가 된 뒤)·원핫 붙이기 전 -- 원핫 꼬리는 안 건드린다.
    - ``boundary_hold`` 샘플에도 **적용한다** -- 그 샘플의 대조 변수는 영상·원핫이고 팔 state 는
      아니다. 오히려 hold 의 action 이 state 팔과 거의 같아(§94.15) state 를 베끼는 지름길이 가장
      강한 샘플이다.
    - 난수는 **전용** ``self._sdrop_rng`` (``_rng`` 와 섞지 않는다 -- image_dropout 동전 열은 그대로).
      프로세스마다 처음 쓸 때(pid 가 바뀌면 다시) ``torch.initial_seed()`` 와 rank 로 시드한다:
      ``Random(0)`` 은 DataLoader 워커 fork 마다 같은 상태로 복제되고 recycle 때마다 처음부터
      되풀이되며, ``set_seed`` 가 rank 마다 같은 seed 를 줘서(accelerate ``device_specific=False``)
      워커 시드도 rank 사이에 같을 수 있다(codex 10/13). 플래그가 없으면 이 RNG 를 만들지도 않아
      플래그 도입 전과 바이트 단위로 같다. **추론·채점에서는 지우지 않는다** (``image_dropout`` 과
      같은 이유로 채점 도구에 새지 않는다).

``boundary_hold``
    4라운드 후보 (docs §94.15). **「장면이 같은 단계 경계」에서 원핫이 갈라야만 풀리는 충돌
    샘플을 데이터에 만든다.** 값 ``f ∈ (0, 1]`` 은 쓰는 비율, ``0``/``false`` 는 없음.
    항목별로 ``0`` 이거나 **공통값 하나**여야 하고 ``trim_idle``·``task_onehot`` 이 필요하다.

    §94.6·§94.9·§94.13 이 같은 벽을 세 번 쳤다: 단계 k 의 끝 장면 ≈ 단계 k+1 의 시작 장면
    (§91, 장면 공유 경계 t03→04·t04→05·t07→08·t10→11)인데 학습 데이터에 **「같은 장면, 다른
    원핫 → 다른 행동」 샘플이 하나도 없다**. 그래서 영상만 봐도 손실이 줄고 원핫은 쓸 이유가
    없다. 원핫을 「더 잘 주는」 변형(ENV 토큰·진행도·증강·언어)은 전부 실패했다 -- 주는 방법이
    아니라 **가를 이유**가 없는 것이 문제다.

    ``trim_idle`` 이 버리는 프레임이 정확히 그 충돌 샘플의 재료다. k+1 에피소드의 앞쪽 정지
    구간 ``[from, t_on − TRIM_LEAD)`` 은 「공유 장면 + 로봇 정지」 이고, 그것을 **직전 단계 k 의
    원핫**으로 재라벨하면 「이 장면에서 원핫이 k 면 머문다 / k+1 이면 출발한다」 가 한 쌍으로
    감독된다. 영상은 같고 원핫만 다르므로 모델이 영상으로는 둘을 가를 수 없다.

    - 재라벨: state 뒤 K 칸과 ENV 토큰 모두 ``(task_onehot[0] − 1) mod K`` -- 단계 1 의 직전은
      **11**(체인의 끝 = task11 끝 장면이 task01 시작 장면이라는 전제, **[추정]**).
    - action 청크: **그 프레임의 action 행(청크 0행)을 K 번 복제**하고 베이스 2칸 = 0,
      진행도 칸 = 1.0, ``action_is_pad`` 전부 False (``pad_hold`` 와 같은 취급).
      그 행은 「정지 중 기록된 명령」 이라 팔 12관절이 state 와 중앙 0.0011 rad 안에서 같다
      (실측, §94.15). **state 의 팔 14칸을 복제하지 않는다** -- 그리퍼 열(6·13)에서 state 와
      action 은 같은 양이 아니다: 물체를 쥐고 있으면 명령은 0(계속 쥐어라)인데 측정값은
      물체가 손가락을 벌려 0.0065~0.0074 가 된다(task02·03·04 실측). state 를 복제하면
      그 차이가 목표가 되어 **그리퍼 명령 범위(0.037)의 약 18%, 코퍼스 pooled std
      0.00389 기준 1.7σ 만큼 「벌려라」** 를 가르친다 -- 「머물기」 라벨이 비커·튜브를 든
      경계에서 쥐는 힘을 빼라고 말하는 셈이다.
      베이스 2칸을 0 으로 **덮는 이유**: ``motion_bounds`` 의 문턱이 0.05 라 정지 구간에도
      0.02 짜리 베이스 명령이 남아 있다(실측) -- 「머물기」 라벨에 그것이 섞이면 안 된다.
    - 영상은 그대로 두고 **``image_dropout`` 을 적용하지 않는다** -- 이 샘플의 뜻이 「영상이
      같은데 원핫이 다르다」 이므로 영상이 가려지면 쌍이 성립하지 않는다 (동전은 열을
      결정적으로 두려고 그대로 뽑고 적용만 건너뛴다).
    - 샘플은 그 데이터셋 풀의 **뒤에 덧붙는다**(``index_maps`` 꼬리). 그래서 ``balance`` 몫
      1/11 은 그대로이고 ``index_maps[0]``(트림 경계)·``_concat_episodes`` 의 span 도 그대로다
      -- 꼬리는 어느 에피소드 span 에도 들지 않으므로 ``EpisodeAwareSampler`` 는 hold 샘플을
      아예 뽑지 않는다 (ACT 는 그 샘플러를 쓰지 않는다).
    - hold 여부는 **받은 프레임의 전역 index** 로 정한다 (위치가 아니라). ``_get_with_retry``
      가 디코드 실패 때 다른 위치를 돌려줄 수 있는데, 정지 프레임은 트림으로 빠져 있어
      index_map 에 hold 로만 들어오므로 index 만으로 유일하게 갈린다.

``action_space`` / ``state_free``
    실기 병목: 모델이 카메라로 물체 자리 어긋남을 보정하지 않고 시연 관절 자세로 그대로 간다
    (lerobot_trossen ``docs/notes/2026-10-14-najy_attempts_insights.md`` 인사이트 1). 팔 state 드롭아웃(J42~J44)은
    행동이 절대 관절 그대로라 이득이 없었다. arXiv 2509.18644 (State-free Policy): state 를 빼면서
    **상대 EEF** 행동을 써야 공간 일반화가 생긴다. 두 키 모두 **항목 전부 같은 값**이어야 한다
    (빠진 항목은 ``"joint"``/``false`` 로 센다 -- ``env_stage_token`` 과 같은 규칙).

    - ``action_space: "rel_eef"`` (기본 ``"joint"``): action 청크의 팔 6칸씩(``eef_kin.ARM_SLICES``)을
      **청크 시작 EEF 좌표계 기준 변위** ``[dp, rotvec]`` 로 바꾼다 (``eef_kin.relative``). 참조
      ``q0`` 는 그 샘플의 ``observation.state`` 팔 칸(라디안, 원핫 붙이기 전). 그리퍼 6·13 과 베이스
      14·15 는 그대로. 위치는 ``apply_base_action`` 뒤·원핫 앞 (16 레이아웃). action 정규화 통계의
      팔 12칸은 상대 EEF 값으로 다시 잰다 (``rel_eef_action_stats`` -- 데이터셋마다 parquet 1회,
      샘플러가 보는 프레임에서 결정적 stride 로 약 ``REL_EEF_STATS_T`` 개 t, t 마다 k=0..K-1 전부).
      원래 관절 공간 action 통계는 체크포인트 옆 ``joint_action_stats.json`` 에 남긴다 (로봇 어댑터용).
      거부: ``state_dropout`` (참조 자세가 오염된다) · ``progress`` · ``boundary_hold`` (머물기 action
      복제가 절대 관절을 가정한다) · ``action_perm``/``state_select``/``scale`` 등 열 변환 (통계 패스가
      원 parquet 열을 읽는다).
    - ``state_free: true``: ``observation.state`` 를 정책 입력에서 뺀다 -- ``_build_meta`` 가 features·stats
      에서 지워 ``robot_state_feature`` 가 없는 ACT 가 생긴다 (robot_state 투영층·토큰 없음). **샘플에서
      키를 지우지는 않는다**: lerobot 0.4.1 ``modeling_act.py:430,454`` (로봇 PC 0.4.4 도 :431,455) 가
      ``batch[OBS_STATE].device`` 를 robot_state_feature 와 무관하게 읽어 키가 없으면 KeyError 다
      (CPU 재현 10/16). 그래서 ENV 토큰까지 다 붙인 뒤 ``__getitem__`` 끝에서 **(1,) 0 자리표시**로
      바꾼다 -- normalizer 는 features 에 없는 키를 건드리지 않고(``normalize_processor.py:254-260``)
      모델은 그 값을 읽지 않는다. 배포·채점에서도 배치에 state 키는 **있어야** 한다 (값은 무시된다).
      거부: 원핫이 있는데 ``env_stage_token`` 이 없음 (단계 정보가 사라진다) · ``state_dropout`` ·
      ``mask_state_dims`` (state 통계가 없다) · ``--multi.stage-heads`` (state 꼬리에서 단계를 읽는다) ·
      ACT 아닌 정책 (자리표시 동작을 확인한 것은 ACT 뿐).
    - ``--policy.path``/``--resume`` 의 체크포인트 사본 매니페스트와 두 값이 다르면 거부한다
      (``lerobot_train`` 이 그 경로에서 매니페스트 쪽 통계로 덮어써 뜻이 조용히 바뀐다).
      의도한 warm start 면 ``ALLOW_ACTION_SPACE_CHANGE=1``.
    - 두 키가 없으면 이 파일의 동작은 도입 전과 바이트 단위로 같다 (RNG 도 안 쓴다).

``base_state``
    What the two base slots of ``observation.state`` (dims 14, 15) carry. The state stays
    16-D either way, so a checkpoint's shapes do not change -- only the meaning of the slots:

    - ``"vel"`` (default): the recorded ``x.vel``/``theta.vel``, i.e. the measured base
      velocity. Because the base has no leader device, this equals ``action[14:16]`` on every
      frame of our data, so replaying recorded observations hands the policy the answer.
    - ``"zero"``: both slots pinned to 0. Carries no information -- the functional twin of the
      14-D state the robot now records by default (``include_base_in_state=false``).
    - ``"odom"``: distance (m) and heading (rad) integrated from the start of the episode,
      *excluding* the current frame -- where the base has got to before action t runs. On the
      robot this is the running sum of the base's own velocity, which the driver can supply.

    Stats for the replaced slots are recomputed from the replaced values.

``--multi.recycle-batches``
    How many batches one dataloader pass yields before the sampler is exhausted. lerobot
    wraps the loader in ``cycle()``, which calls ``iter()`` again when a pass ends, and that
    tears down the worker processes and spawns fresh ones. Without a bound the workers live
    for the whole run and whatever they leak accumulates until the machine OOMs -- which is
    what killed two runs here (a worker reached 16.2 GB; 7 ranks x 6 workers does not fit in
    503 GB). Set it low enough that a worker never grows dangerously; 0 disables recycling.

A decode failure on a single frame is not allowed to kill the run: under DDP one dead rank
leaves the other seven spinning forever in all-reduce, so a multi-day job stalls silently on
one bad sample. ``__getitem__`` retries instead, and reports what it skipped at the end.

The failures seen here are transient rather than corruption -- ffmpeg decodes every file in
the corpus cleanly, and the frames that killed a training run replay fine on their own. They
only appear with 8 ranks x 6 workers all decoding at once, so the retry first tries the same
frame again, then neighbours, then jumps somewhere else in the dataset (a different video
file) rather than grinding away at the same few frames. Without it a merged corpus is sampled uniformly,
    which pins each source's share to its frame count -- GIST alone would be ~60% and the
    small community sets would vanish.

Manifest (JSON list)::

    [
      {"repo_id": "kiroaiseoul/task08_takeout_and_put_beaker_gist",
       "root": "data/gist/task8-swap-beakers-in-fridge_0804", "weight": 3.0},
      {"repo_id": "mrrl-emcnei/trossen_ai_mobile_handoff", "action_perm": "base_first"}
    ]

Usage::

    accelerate launch --num_processes=8 scripts/train_multi.py \
        --multi.manifest=configs/foundation_datasets.json \
        --policy.type=smolvla --output_dir=outputs/foundation --steps=200000
"""

import copy
import glob
import importlib.util
import os
import random
import json
import math
import logging
import sys
import time
import threading
from pathlib import Path

import datasets as hf_datasets
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import torch.utils.data as torch_data
from torch.utils.data import WeightedRandomSampler

import lerobot.scripts.lerobot_train as lerobot_train
from lerobot.datasets.compute_stats import aggregate_stats
from lerobot.datasets.factory import resolve_delta_timestamps
from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
from lerobot.datasets.transforms import ImageTransforms

# 16-D action layouts. Ours puts the base last; some hub datasets put it first.
BASE_FIRST_TO_BASE_LAST = list(range(2, 16)) + [0, 1]
ACTION_KEY = "action"
STATE_KEY = "observation.state"
BASE = slice(14, 16)
BASE_STATE_MODES = ("vel", "zero", "odom")
BASE_ACTION_MODES = ("vel", "odom")

# ── 재학습 데이터 플래그 (계획 §1.1) ──────────────────────────────────────────────
DATA_FLAGS = ("trim_idle", "pad_hold", "progress")
# 팔 12관절 (그리퍼 6·13 과 베이스 14·15 를 뺀 것). 동작 라벨은 이 열로만 잰다 --
# 그리퍼는 물체를 쥐는 동안에도 미세하게 움직여 「출발」 을 조기 발화시킨다.
ARM = [0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12]
MOVE_THR = 0.05          # 팔 12관절 L2 변위(rad) · 베이스 명령 절대값 문턱 (stage_start_check 와 같은 값)
TRIM_LEAD = 10           # trim_idle 이 출발 시각 앞으로 남기는 프레임 수
# progress 칸의 **고정** 통계. 데이터에서 재면 트림·길이 분포에 따라 런마다 흔들려
# 비교가 깨진다. p 는 설계상 [0,1] 균등에 가까우므로 균등분포의 모멘트를 쓴다
# (std = 1/sqrt(12) = 0.28867513). 원핫 칸을 0/1 고정 통계로 두는 것과 같은 선례.
PROGRESS_FILL = {"mean": 0.5, "std": 0.28867513, "min": 0.0, "max": 1.0,
                 "q01": 0.01, "q10": 0.1, "q50": 0.5, "q90": 0.9, "q99": 0.99}
# 원-핫 칸: 평균 0·표준편차 1 → 정규화 후에도 0/1 이 그대로 남는다.
ONEHOT_FILL = {"mean": 0.0, "std": 1.0, "min": 0.0, "max": 1.0}

# ── 2라운드: 단계 원핫을 ACT 인코더의 **별도 토큰**으로 (docs §94.7) ───────────────────
# 키가 정확히 이 이름이면 lerobot 0.4.1 이 ``FeatureType.ENV`` 로 잡고
# (``datasets/utils.py:714``) ACT 가 ``encoder_env_state_input_proj`` 로 인코더 토큰을
# 하나 더 만든다 (``policies/act/modeling_act.py:343-345, 464-465``).
# state 뒤 K 칸은 **그대로 둔다** -- 27D 폭 검사와 배포 패치 호환을 깨지 않으려고.
ENV_STATE_KEY = "observation.environment_state"
# ENV 는 ACT 의 ``normalization_mapping`` 에 없어 정규화가 IDENTITY 다
# (``processor/normalize_processor.py:305``) -- 통계는 쓰이지 않지만 ``dataset_stats`` 를
# 키로 색인하는 쪽이 있을 수 있어 원핫과 같은 0/1 고정값을 넣어 둔다.
ENV_STAGE_FILL = {"mean": 0.0, "std": 1.0, "min": 0.0, "max": 1.0}

# ── 3라운드 후보: 영상 모달리티 드롭아웃 (docs §94.10) ─────────────────────────────
# 매니페스트 ``image_dropout`` 의 특수 키. 세 카메라를 **한 번의 동전**으로 같이 가린다.
IMAGE_DROPOUT_ALL = "all"

# ── §94.62: 팔 state 드롭아웃. ``dims`` 이름 → 16D state 칸 (원핫 꼬리 16~ 은 넣을 수 없다).
STATE_DROPOUT_DIMS = {"arm": ARM}

# ── 상대 EEF 행동공간 · state 입력 제거 (arXiv 2509.18644, 모듈 docstring ``action_space``) ──────
ACTION_SPACES = ("joint", "rel_eef")
REL_EEF_STATS_T = 20000          # 데이터셋당 상대 EEF 통계에 쓰는 청크 시작 프레임 수 (stride 로 대략 맞춘다)
REL_EEF_MAX_ABS_RAD = 3.5        # 통계 패스의 「팔 칸이 라디안인가」 검사 (관절 한계 ±π 남짓)
JOINT_ACTION_STATS_FILE = "joint_action_stats.json"
_EEF_KIN = None


def _eef_kin():
    """``scripts/eef_kin.py`` 를 **플래그가 켜졌을 때만** 읽는다 (플래그 없으면 import 부작용 없음)."""
    global _EEF_KIN
    if _EEF_KIN is None:
        spec = importlib.util.spec_from_file_location("eef_kin", Path(__file__).with_name("eef_kin.py"))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _EEF_KIN = mod
    return _EEF_KIN


def apply_rel_eef_action(action: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
    """절대 관절 청크 ``(K, 16)`` → 팔 6칸씩 청크 시작 EEF 기준 ``[dp, rotvec]`` (``eef_kin.relative``).

    ``state`` 는 그 샘플의 16D(또는 14D) state -- 팔 칸 ``ARM_SLICES`` 가 참조 자세 ``q0`` 다 (라디안).
    float64 numpy 로 계산하고 원래 dtype 으로 돌려놓는다. 그리퍼(6·13)·베이스(14·15)는 그대로.
    ``action_is_pad`` 꼬리는 lerobot 이 마지막 action 으로 클램프해 둔 값이라 손대지 않는다.
    """
    if action.ndim != 2 or state.ndim != 1 or state.shape[-1] < 13 or action.shape[-1] < 13:
        raise ValueError(f"rel_eef: action (K, ≥13)·state (≥13,) 이어야 한다 "
                         f"(받은 것 {tuple(action.shape)}, {tuple(state.shape)})")
    kin = _eef_kin()
    q0 = state.detach().cpu().numpy().astype(np.float64)
    act = action.detach().cpu().numpy().astype(np.float64)
    out = act.copy()
    for a0, a1 in kin.ARM_SLICES:
        out[:, a0:a1] = kin.relative(q0[a0:a1], act[:, a0:a1])
    return torch.as_tensor(out, dtype=action.dtype)


# 로봇 어댑터(lerobot_trossen rel_eef_patch.py POS_TOL_M·ROT_TOL_RAD·STEP_JUMP_RAD)가 그 팔을 멈추는 IK 기준 -- 값을 같이 바꾼다
IK_HOLD_POS_M, IK_HOLD_ROT_RAD, IK_HOLD_JUMP_RAD = 5e-3, 0.05, 0.3


def rel_chunk_to_joint(chunk: np.ndarray, q_obs: np.ndarray, return_err: bool = False, hold_from: dict | None = None):
    """정책이 낸 **역정규화된** 상대 EEF 청크 ``(K, 16)`` 를 절대 관절 청크 ``(K, 16)`` 로 되돌린다.

    ``q_obs`` 는 청크를 질의한 순간의 측정 관절 (16D 또는 14D, 원핫 붙이기 전) -- 학습의 ``q0`` 와
    같은 자리다. 팔 6칸씩 ``eef_kin.chunk_to_joints`` (IK, 스텝마다 앞 해를 시드로). 그리퍼·베이스는
    그대로 복사. ``return_err=True`` 면 ``(q, 위치 잔차 최대 m, 회전 잔차 최대 rad)``.
    ``hold_from`` 에 dict 를 주면 팔마다(``"left"``·``"right"``) 로봇 어댑터가 그 팔을 멈출 첫 스텝을 채운다
    (``IK_HOLD_*`` 기준: 비유한 · 위치 잔차 · 회전 잔차 · 앞 해에서 한 관절이라도 튐; 없으면 -1). 반환 청크는 바꾸지 않는다.
    """
    kin = _eef_kin()
    chunk = np.asarray(chunk, dtype=np.float64)
    q_obs = np.asarray(q_obs, dtype=np.float64).reshape(-1)
    if chunk.ndim != 2 or chunk.shape[-1] < 13 or q_obs.shape[0] < 13:
        raise ValueError(f"rel_chunk_to_joint: chunk (K, ≥13)·q_obs (≥13,) (받은 것 {chunk.shape}, {q_obs.shape})")
    out = chunk.copy()
    ep = er = 0.0
    for side, (a0, a1) in zip(("left", "right"), kin.ARM_SLICES):
        q, pe, re = kin.chunk_to_joints(q_obs[a0:a1], chunk[:, a0:a1])
        out[:, a0:a1] = q
        ep, er = max(ep, float(pe.max())), max(er, float(re.max()))
        if hold_from is not None:
            prev = np.vstack([q_obs[a0:a1][None], q[:-1]])  # 각 스텝의 IK 시드 = 앞 스텝 해 (첫 스텝은 측정 관절)
            bad = (~np.all(np.isfinite(q), axis=1) | ~np.isfinite(pe) | ~np.isfinite(re) | (pe > IK_HOLD_POS_M)
                   | (re > IK_HOLD_ROT_RAD) | (np.max(np.abs(q - prev), axis=1) > IK_HOLD_JUMP_RAD))
            hold_from[side] = int(np.argmax(bad)) if bad.any() else -1
    return (out, ep, er) if return_err else out


def trained_action_space(ckpt) -> tuple[str | None, bool | None]:
    """체크포인트(``pretrained_model`` 또는 그 위) → 학습 매니페스트 사본의 ``(action_space, state_free)``.

    사본은 ``<output_dir>/multi_manifest.json`` (학습 런은 세 단계 위, 배포·허브 사본은 같은 폴더) --
    ``eval_offline.trained_manifest`` 와 같은 탐색. 사본이 없으면 ``(None, None)`` (사본을 남기기 전의
    옛 관절 체크포인트). 단 같은 자리에 ``joint_action_stats.json`` 이 있으면 rel_eef 런인데 사본만 빠진
    것이므로 ``SystemExit`` -- 관절로 가정하면 조용히 틀린다.
    """
    ckpt = Path(ckpt)
    for d in (ckpt, *ckpt.resolve().parents[:4]):
        p = d / "multi_manifest.json"
        if p.exists():
            man = json.loads(p.read_text())
            if not man:
                break
            return str(man[0].get("action_space", "joint")), bool(man[0].get("state_free", False))
        if (d / JOINT_ACTION_STATS_FILE).exists():
            raise SystemExit(f"{d}: {JOINT_ACTION_STATS_FILE} 는 있는데 multi_manifest.json 이 없다 -- "
                             f"rel_eef 체크포인트로 보인다. 사본 매니페스트를 체크포인트 옆에 두라")
    return None, None


def checkpoint_action_space(ckpt, cfg, allow_rel_eef: bool = False) -> tuple[str, bool]:
    """채점 도구 공용 관문 -- ``(action_space, state_free)`` 를 돌려주고, 모르는 도구면 rel_eef 를 막는다.

    ``state_free`` 는 **정책 설정**(``cfg.input_features`` 에 state 가 없음)으로 판정하고 사본 매니페스트와
    대조한다 (``policy_has_env_token`` 과 같은 이유 -- 채점 매니페스트는 학습 플래그를 안 든다).
    ``allow_rel_eef=False`` 인 도구에서 rel_eef·state_free 체크포인트를 만나면 ``SystemExit``: 상대 EEF
    출력을 관절로 읽어 MAE 를 내면 조용히 틀린다. 변환을 아는 도구(``eval_rollout``·``start_chunk_check``)만
    ``True`` 를 넘기고 ``rel_chunk_to_joint`` 로 되돌려 채점한다.
    """
    space, sf_man = trained_action_space(ckpt)
    feats = getattr(cfg, "input_features", None) or {}
    sf_cfg = STATE_KEY not in feats
    if sf_man is not None and bool(sf_man) != sf_cfg:
        raise SystemExit(f"{ckpt}: 사본 매니페스트 state_free={sf_man} 인데 정책 input_features 에 state 가 "
                         f"{'없다' if sf_cfg else '있다'} -- 사본이 다른 런의 것이다")
    space = space or "joint"
    if space not in ACTION_SPACES:
        raise SystemExit(f"{ckpt}: 모르는 action_space {space!r}")
    if (space != "joint" or sf_cfg) and not allow_rel_eef:
        raise SystemExit(f"{ckpt}: action_space={space} state_free={sf_cfg} 체크포인트다 -- 이 도구는 상대 EEF 를 "
                         f"관절로 되돌리지 않아(또는 state 를 입력으로 가정해) 조용히 틀린다. "
                         f"eval_rollout.py·start_chunk_check.py 를 써라")
    return space, sf_cfg


def odometry_table(dataset: LeRobotDataset) -> tuple[np.ndarray, np.ndarray]:
    """에피소드 시작부터 적분한 프레임별 (거리 m, 헤딩 rad) 과 에피소드 끝 index.

    반환: ``(cum, last)`` -- ``cum[i]`` 는 전역 index ``i`` 의 배타적 누적,
    ``last[i]`` 는 그 프레임이 속한 에피소드의 마지막 전역 index.

    Row ``i`` is indexed by the dataset's global ``index`` column. The sum is exclusive: frame
    t holds the integral of frames before t, which is where the base is when observation t is
    taken. Integrates the *measured* velocity in ``observation.state``, as the robot would.
    """
    files = sorted(glob.glob(str(Path(dataset.root) / "data" / "**" / "*.parquet"), recursive=True))
    df = pd.concat([pd.read_parquet(f, columns=["index", "episode_index", STATE_KEY]) for f in files])
    df = df.sort_values("index")
    vel = np.stack(df[STATE_KEY].to_numpy())[:, BASE].astype(np.float64) / dataset.meta.fps
    ep = df["episode_index"].to_numpy()
    cum = np.zeros_like(vel)
    for col in range(2):
        cum[:, col] = pd.Series(vel[:, col]).groupby(ep).cumsum().to_numpy() - vel[:, col]
    out = np.zeros((int(df["index"].max()) + 1, 2), dtype=np.float32)
    out[df["index"].to_numpy()] = cum
    # 각 프레임이 속한 에피소드의 **마지막 전역 index**. 청크 조회를 여기서 잘라야 한다 --
    # lerobot 은 청크 질의를 에피소드로 클램프하는데(lerobot_dataset.py:911-925) odom 조회에는
    # 그 클램프가 없어서, 패딩 스텝이 다음 에피소드의 odom(0 에서 재시작)을 읽는다.
    # 실측(task03 t=186, chunk 30): 목표가 −0.993 rad 에서 0.000 으로 57° 점프하고
    # 30 스텝 중 24 개가 그 상태다. (frame, step) 쌍의 약 5.8%.
    last = np.zeros(out.shape[0], dtype=np.int64)
    gi = df["index"].to_numpy()
    for _, rows in pd.Series(gi).groupby(ep).groups.items():
        sel = gi[np.asarray(rows)]
        last[sel] = sel.max()
    return out, last


def motion_onsets(S, A, thr: float = MOVE_THR) -> tuple[int, int]:
    """에피소드의 (팔 출발 프레임, 베이스 출발 프레임). 없으면 ``len(S)``.

    팔은 **첫 자세 기준** 12관절 L2 변위가 ``thr`` 을 넘는 첫 프레임, 베이스는 명령
    ``action[14]``·``action[15]`` 의 절대값이 ``thr`` 을 넘는 첫 프레임이다.
    ``motion_bounds`` 와 ``stage_start_check.onset`` 이 **이 한 함수**를 같이 쓴다.
    """
    S = np.asarray(S)
    A = np.asarray(A)
    n = len(S)
    arm = S[:, ARM]
    d = np.sqrt(((arm - arm[0]) ** 2).sum(-1))
    t_arm = int(np.argmax(d > thr)) if (d > thr).any() else n
    b = (np.abs(A[:, 14]) > thr) | (np.abs(A[:, 15]) > thr)
    t_base = int(np.argmax(b)) if b.any() else n
    return t_arm, t_base


def motion_bounds(S, A, thr: float = MOVE_THR) -> tuple[int, int]:
    """에피소드의 (출발 프레임 ``t_on``, 마지막 동작 프레임 ``t_last``) -- 에피소드 내 상대 index.

    - ``t_on`` = min(팔 출발, 베이스 출발). 동작이 전혀 없으면 ``len(S)``.
    - ``t_last`` = **끝 자세 기준** 팔 변위가 ``thr`` 을 넘거나 베이스 명령이 ``thr`` 을 넘는
      **마지막** 프레임. 즉 그 뒤로는 더 움직일 것이 남아 있지 않은 시점. 없으면 ``-1``.

    무효 판정은 호출자 몫이다: ``t_on >= len(S)`` (동작 없음) 또는 ``t_last - t_on < 1``
    (구간 길이 0) 이면 시연이 아니다.

    **학습(`trim_idle`·`progress`)·`progress_check`·`stage_start_check` 가 이 함수 하나를
    쓴다** -- 라벨이 세 곳에서 갈리면 채점이 학습을 못 본다. 시그니처를 바꾸지 마라.
    """
    S = np.asarray(S)
    A = np.asarray(A)
    t_arm, t_base = motion_onsets(S, A, thr)
    t_on = min(t_arm, t_base)
    arm = S[:, ARM]
    d_end = np.sqrt(((arm - arm[-1]) ** 2).sum(-1))
    moving = (d_end > thr) | (np.abs(A[:, 14]) > thr) | (np.abs(A[:, 15]) > thr)
    t_last = int(np.nonzero(moving)[0].max()) if moving.any() else -1
    return t_on, t_last


class MotionTable(dict):
    """``{episode_index: (from, to, t_on_abs, t_last_abs)}`` + 드롭된 에피소드 목록 ``.dropped``.

    ``from``/``to`` 는 전역 행 index(에피소드 표의 ``dataset_from_index``/``to``),
    ``t_on_abs``/``t_last_abs`` 는 ``from + 상대 index`` 다.
    """

    def __init__(self, *args, dropped=None, corrupt=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.dropped: list[int] = list(dropped or [])
        # 행이 겹쳐 녹화된 손상 에피소드 {ep: 사유} -- 표에서 빠진다. 매니페스트가 고르면 생성자가 멈춘다 (10/12, GIST task4 ep1045)
        self.corrupt: dict[int, str] = dict(corrupt or {})


def motion_table(dataset: LeRobotDataset, episodes: list[int] | None = None) -> MotionTable:
    """에피소드별 (from, to, 출발 시각, 마지막 동작 시각). ``odometry_table`` 과 같은 parquet 1회 패스.

    동작이 없는 에피소드(시연이 아닌 녹화 사고)는 **표에서 드롭**하고 warning 을 남긴다 --
    반환값의 ``.dropped`` 에 목록이 있다. 표에 없는 에피소드는 ``_frame_indices`` 가 프레임을
    아예 만들지 않으므로 학습에서 완전히 빠진다.

    parquet 의 (from, to) 가 메타 에피소드 표와 어긋나면 ``SystemExit`` -- 트림 경계와
    progress 조회가 전역 index 로 돌아가므로 이 둘이 어긋나면 전부 조용히 틀린다.
    """
    files = sorted(glob.glob(str(Path(dataset.root) / "data" / "**" / "*.parquet"), recursive=True))
    df = pd.concat([pd.read_parquet(f, columns=["index", "episode_index", "frame_index",
                                                STATE_KEY, ACTION_KEY]) for f in files])
    df = df.sort_values(["episode_index", "frame_index"])
    rows = _episode_rows(dataset).set_index("episode_index")
    keep = ({int(e) for e in episodes} if episodes is not None
            else {int(e) for e in rows.index})

    out: dict[int, tuple[int, int, int, int]] = {}
    dropped: list[int] = []
    corrupt: dict[int, str] = {}
    for ep, g in df.groupby("episode_index"):
        ep = int(ep)
        if ep not in keep:
            continue
        S = np.stack(g[STATE_KEY].to_numpy()).astype(np.float64)
        A = np.stack(g[ACTION_KEY].to_numpy()).astype(np.float64)
        # 라벨에 필요한 것: state 의 팔 12관절(ARM, 최대 색인 12 → 13칸 이상)과 **action** 의
        # 베이스 열 14:16. state 가 14D 인 데이터셋(베이스 칸 없이 녹화된 새 task06)은 그대로
        # 쓸 수 있다 -- 베이스 동작은 action 에서 읽는다. 열이 더 좁으면 조용히 **다른 관절**을
        # 베이스로 읽게 되므로 거기서 멈춘다.
        if S.shape[1] <= max(ARM) or A.shape[1] < 16:
            raise SystemExit(
                f"{dataset.repo_id}: trim_idle/progress 에 필요한 열이 없다 "
                f"(state {S.shape[1]}D -- 팔 12관절에 {max(ARM) + 1}칸 필요, "
                f"action {A.shape[1]}D -- 베이스 열 14:16 필요)")
        gi = g["index"].to_numpy().astype(np.int64)
        frm, to = int(gi.min()), int(gi.max()) + 1
        if to - frm != len(gi):
            # 표는 캐시를 위해 데이터셋 **전체**를 본다 -- 매니페스트가 안 고른 손상 에피소드로 멈추지 않게 기록만 하고,
            # 고른 경우는 생성자가 SystemExit 한다 (GIST task4 ep1045: 같은 프레임이 parquet 두 파일에 겹쳐 832 행 / 522 index)
            corrupt[ep] = f"전역 index 가 연속이 아니다 ({frm}..{to}, {len(gi)} 행)"
            continue
        if ep in rows.index:
            e_frm = int(rows.loc[ep, "dataset_from_index"])
            e_to = int(rows.loc[ep, "dataset_to_index"])
            if (frm, to) != (e_frm, e_to):
                raise SystemExit(
                    f"{dataset.repo_id} ep{ep}: parquet 범위 ({frm}, {to}) 가 에피소드 표 "
                    f"({e_frm}, {e_to}) 와 다르다")
        t_on, t_last = motion_bounds(S, A)
        if t_on >= len(S) or t_last - t_on < 1:
            dropped.append(ep)
            continue
        out[ep] = (frm, to, frm + t_on, frm + t_last)

    if dropped:
        logging.warning(
            f"{dataset.repo_id}: 무동작 에피소드 {len(dropped)}개 (동작 라벨 없음, **이 "
            f"데이터셋 전체 기준**) -- {dropped}. 매니페스트가 고른 것만 실제로 드롭된다")
    if corrupt:
        logging.warning(f"{dataset.repo_id}: 손상 에피소드 {len(corrupt)}개(행 겹침) -- {sorted(corrupt)[:10]}. "
                        f"매니페스트가 고르면 멈춘다")
    if not out:
        raise SystemExit(f"{dataset.repo_id}: 동작이 있는 에피소드가 하나도 없다")
    return MotionTable(out, dropped=dropped, corrupt=corrupt)


def apply_base_state(state: torch.Tensor, mode: str, odom=None) -> torch.Tensor:
    """Rewrite the base slots of one state vector for ``mode``; ``odom`` is (dist, heading).

    ``"zero"`` 는 **14D state 를 16D 로 0 패딩**하는 일도 한다. 로봇이 지금
    ``include_base_in_state=false`` 로 녹화해 베이스 칸이 아예 없는 데이터셋(새 task06,
    codebase v3.0)이 생겼는데, zero 모드의 뜻이 「그 두 칸은 0」 이므로 패딩이 곧 정답이다.
    학습(``ConcatLeRobotDataset``)과 채점(``eval_rollout``·``closedloop_act``)이 이 함수를
    같이 쓰므로 한 곳만 고치면 된다.
    """
    if mode == "vel":
        return state
    if state.shape[-1] < 16:
        if mode != "zero":
            raise ValueError(
                f"base_state={mode!r} 는 16D state 가 필요하다 (받은 것 {state.shape[-1]}D). "
                f"베이스 칸 없이 녹화된 데이터셋은 base_state='zero' 만 쓸 수 있다")
        pad = torch.zeros(*state.shape[:-1], 16 - state.shape[-1], dtype=state.dtype)
        state = torch.cat([state, pad], dim=-1)
    state = state.clone()
    if mode == "zero":
        state[..., BASE] = 0.0
    elif mode == "odom":
        state[..., BASE] = torch.as_tensor(odom, dtype=state.dtype)
    else:
        raise ValueError(f"base_state must be one of {BASE_STATE_MODES}, got {mode!r}")
    return state


def apply_base_action(action: torch.Tensor, mode: str, odom_rows, fps: float) -> torch.Tensor:
    """베이스 action 을 속도에서 **누적 위치**로 바꾼다 (H10, docs §49).

    팔이 잘 되는 이유는 **절대 관절각**이라 청크마다 목표를 다시 찍어 오차가 누적되지
    않기 때문이다. 베이스는 속도라 ``각도 = ∫속도·dt`` 로 적분돼 모든 스텝 오차가 쌓인다.
    이 변환은 베이스를 팔과 같은 구조로 만든다.

    스텝 k 의 목표는 **그 스텝을 실행한 뒤의 위치**다::

        target[k] = odom[t+k] + action_vel[k] / fps

    ``odom`` 테이블은 배타적(프레임 t 는 t 이전의 적분)이므로 위 식이 곧 ``odom[t+k+1]`` 이다.
    실기 배포는 차분으로 되돌린다: ``vel[k] = (target[k] - target[k-1]) * fps``,
    ``target[-1]`` 은 현재 오도메트리다.

    ⚠️ ``odom`` 은 ``observation.state`` 의 **측정** 속도를 적분한 것이다. 우리 데이터에서는
    ``action[14:16] == state[14:16]`` 이 100% 여서(docs §41) 같은 테이블을 쓸 수 있다.
    그 등식이 깨진 데이터셋에서는 action 쪽 테이블을 따로 만들어야 한다.
    """
    if mode == "vel":
        return action
    if mode != "odom":
        raise ValueError(f"base_action must be one of {BASE_ACTION_MODES}, got {mode!r}")
    action = action.clone()
    base = torch.as_tensor(odom_rows, dtype=action.dtype)
    if base.ndim == 1:                      # 프레임 하나
        action[..., BASE] = base + action[..., BASE] / fps
    else:                                   # 청크 (K, 2)
        k = min(base.shape[0], action.shape[0])
        action[:k, BASE] = base[:k] + action[:k, BASE] / fps
        if k < action.shape[0]:             # 에피소드 끝 패딩 -- 마지막 목표를 유지한다
            action[k:, BASE] = action[k - 1, BASE]
    return action


def _base_action_stats(stats: dict, mode: str, values: np.ndarray | None) -> dict:
    """누적 위치로 바꾼 베이스 칸의 action 통계. 정규화가 모델이 보는 것과 맞아야 한다."""
    if mode == "vel" or ACTION_KEY not in stats:
        return stats
    out = copy.deepcopy(stats)
    st = out[ACTION_KEY]
    new = {"mean": values.mean(0), "std": values.std(0),
           "min": values.min(0), "max": values.max(0)}
    # q* 도 함께 교체한다. 남겨 두면 속도 통계가 되고, NormalizationMode 를
    # QUANTILES/QUANTILE10 으로 바꾸는 순간 조용히 틀린다 (types.py:34-39).
    if values is not None:
        for q in ("q01", "q10", "q50", "q90", "q99"):
            if q in st:
                new[q] = np.quantile(values, float(q[1:]) / 100.0, axis=0)
    # q* 도 함께 교체한다. 남겨 두면 속도 통계가 되고, NormalizationMode 를
    # QUANTILES/QUANTILE10 으로 바꾸는 순간 조용히 틀린다 (types.py:34-39).
    if values is not None:
        for q in ("q01", "q10", "q50", "q90", "q99"):
            if q in st:
                new[q] = np.quantile(values, float(q[1:]) / 100.0, axis=0)
    for key, vec in new.items():
        if key in st:
            arr = np.asarray(st[key], dtype=np.float64).copy()
            arr[BASE] = vec
            st[key] = arr
    return out


def _pad_state_stats(stats: dict, label: str, n: int = 16) -> dict:
    """14D ``observation.state`` 통계를 ``n`` 차원으로 0 패딩한다 (``base_state="zero"`` 전용).

    베이스 칸 없이 녹화된 데이터셋을 16D 합본에 섞을 때 쓴다. 샘플 쪽은
    ``apply_base_state`` 가 0 을 채우므로 그 채널의 값은 상수 0 이고, 따라서
    mean/std/min/max 가 모두 0 이다 -- ``_base_state_stats`` 의 zero 모드와 **같은 값**이다.
    ``q*`` 도 상수 0 의 분위수라 0 이다 (zero 모드가 q* 를 손대지 않는 것은 그쪽 입력이
    16D 라 이미 베이스 칸이 있기 때문이고, 여기선 칸 자체를 새로 만든다).
    """
    if STATE_KEY not in stats:
        return stats
    st = stats[STATE_KEY]
    arr0 = np.asarray(st.get("mean", []))
    if not arr0.ndim or arr0.shape[-1] >= n:
        return stats
    out = copy.deepcopy(stats)
    st = out[STATE_KEY]
    for name, value in list(st.items()):
        if name == "count":
            continue
        arr = np.asarray(value, dtype=np.float64)
        if arr.ndim and arr.shape[-1] < n:
            pad = np.zeros(arr.shape[:-1] + (n - arr.shape[-1],), dtype=arr.dtype)
            st[name] = np.concatenate([arr, pad], axis=-1)
    logging.info(f"{label}: observation.state 통계 {int(arr0.shape[-1])}D → {n}D 0 패딩 (base_state=zero)")
    return out


def _base_state_stats(stats: dict, mode: str, values: np.ndarray | None) -> dict:
    """Stats for the replaced base slots, so normalization matches what the model sees."""
    if mode == "vel" or STATE_KEY not in stats:
        return stats
    out = copy.deepcopy(stats)
    st = out[STATE_KEY]
    if mode == "zero":
        new = {"mean": np.zeros(2), "std": np.zeros(2), "min": np.zeros(2), "max": np.zeros(2)}
    else:
        new = {"mean": values.mean(0), "std": values.std(0),
               "min": values.min(0), "max": values.max(0)}
    for name, vec in new.items():
        if name in st:
            arr = np.asarray(st[name], dtype=np.float64).copy()
            arr[BASE] = vec
            st[name] = arr
    return out


def apply_task_onehot(state: torch.Tensor, onehot: tuple[int, int] | None) -> torch.Tensor:
    """state 뒤에 태스크 원-핫 K 칸을 붙인다 (2호기 T7, docs S2-17).

    ACT 는 언어 입력이 없어 단일 모델이 지금 어느 단계인지 알 길이 없다. 매니페스트
    ``task_onehot: [i, K]`` 가 있으면 state 를 16+K 차원으로 늘리고 i 번째 칸만 1 로 둔다.
    학습(``ConcatLeRobotDataset``)과 채점(``eval_rollout.py``)이 **이 함수 하나**를 같이 쓴다.
    """
    if not onehot:
        return state
    i, k = int(onehot[0]), int(onehot[1])
    extra = torch.zeros(*state.shape[:-1], k, dtype=state.dtype)
    extra[..., i] = 1.0
    return torch.cat([state, extra], dim=-1)


def apply_env_stage_token(batch: dict, stage_idx: int | None, k: int | None,
                          like: str = STATE_KEY) -> dict:
    """``batch``/``item`` 에 단계 원핫을 ``observation.environment_state`` 로 넣는다 (§94.7).

    ``k`` 가 ``None``/0 이면 **아무것도 하지 않는다** -- ENV feature 가 없는 체크포인트
    (M1·TPH)에서 채점 도구가 기존과 완전히 같이 돌게 하는 것이 이 분기다.

    모양·dtype·device 는 ``batch[like]`` (기본 ``observation.state``) 에서 가져온다.
    그래서 아이템 ``(27,)`` → ``(K,)``, 배치 ``(B, 27)`` → ``(B, K)`` 가 저절로 맞는다.
    ``stage_idx=None`` 은 전부 0 -- ``stage_cond_diag`` 의 ``hot_zero`` 교란용.

    학습(``ConcatLeRobotDataset.__getitem__``)과 채점 도구 전부가 이 함수 하나를 쓴다.
    """
    if not k:
        return batch
    ref = batch[like]
    extra = torch.zeros(*ref.shape[:-1], int(k), dtype=ref.dtype, device=ref.device)
    if stage_idx is not None:
        extra[..., int(stage_idx)] = 1.0
    batch[ENV_STATE_KEY] = extra
    return batch


def policy_has_env_token(cfg) -> int | None:
    """체크포인트가 ENV 단계 토큰으로 학습됐으면 그 K, 아니면 ``None``.

    판정 근거는 **정책 설정**이다 (``cfg.input_features``) -- 매니페스트가 아니다.
    채점에 쓰는 홀드아웃 매니페스트(``all11_task*_ho_hot.json``)는 학습 플래그를
    들고 있지 않으므로, 매니페스트로 판정하면 ENV 로 학습한 모델에서 키가 빠져
    ``modeling_act.py:465`` 가 KeyError 로 죽는다.
    """
    feats = getattr(cfg, "input_features", None) or {}
    ft = feats.get(ENV_STATE_KEY)
    if ft is None:
        return None
    shape = getattr(ft, "shape", None)
    if shape is None and isinstance(ft, dict):
        shape = ft.get("shape")
    return int(shape[0])


def _extend_feature_meta(meta, key: str, names: list[str], fill: dict):
    """``meta`` 의 feature ``key`` 에 칸을 덧붙이고 그 칸의 통계를 ``fill`` 로 채운다.

    원-핫(state +K)과 진행도(action +1)가 이 한 함수를 쓴다. 정책 입출력 차원은
    ``factory.py:390-406`` 이 ``meta.info`` 에서 잡으므로 여기서 늘린 모양이 그대로 모델이 된다.

    ``fill`` 에 없는 통계 이름은 ``q*`` 면 0.5, 그 밖이면 0.0 으로 둔다.
    ``meta.info["features"]`` 는 datasets[0] 과 공유되는 dict 라 깊은 복사 후 고친다.
    """
    k = len(names)
    info = copy.deepcopy(meta.info)
    ft = info["features"][key]
    n = int(ft["shape"][0])
    ft["shape"] = [n + k]
    old = ft.get("names")
    if isinstance(old, list):
        ft["names"] = list(old) + list(names)
    meta.info = info
    st = dict(meta.stats[key])
    for name, val in st.items():
        arr = np.asarray(val)
        if arr.ndim and arr.shape[-1] == n:
            pad = np.full(arr.shape[:-1] + (k,),
                          fill.get(name, 0.5 if name.startswith("q") else 0.0),
                          dtype=arr.dtype)
            st[name] = np.concatenate([arr, pad], axis=-1)
    meta.stats = {**meta.stats, key: st}
    return meta


def _task_onehot_meta(meta, k: int):
    """원-핫 칸의 통계(평균 0·표준편차 1 → 정규화 후에도 0/1)와 feature 모양을 늘린다."""
    return _extend_feature_meta(meta, STATE_KEY,
                                [f"task_onehot_{j}" for j in range(k)], ONEHOT_FILL)


def _env_stage_meta(meta, k: int):
    """``observation.environment_state`` feature 와 통계를 **새 키로** 추가한다 (§94.7).

    ``_extend_feature_meta`` 는 있는 feature 를 늘리는 함수라 새 키에는 못 쓴다.
    ``meta.info["features"]`` 는 datasets[0] 과 공유되는 dict 이므로 깊은 복사 후 고친다
    (``_extend_feature_meta`` 와 같은 관행).

    정책 입출력 차원은 ``factory.py:405-406`` 이 ``meta.info`` 에서 잡으므로 여기서
    넣은 모양이 그대로 ``encoder_env_state_input_proj`` 의 입력 폭이 된다.
    통계는 IDENTITY 라 쓰이지 않지만 state 통계와 같은 키 집합으로 채워 둔다.
    """
    info = copy.deepcopy(meta.info)
    info["features"][ENV_STATE_KEY] = {
        "dtype": "float32",
        "shape": [int(k)],
        "names": [f"task_onehot_{j}" for j in range(int(k))],
    }
    meta.info = info
    ref = meta.stats.get(STATE_KEY, {})
    st = {}
    for name in ref:
        if name == "count":
            st[name] = np.asarray(ref[name]).copy()
            continue
        val = ENV_STAGE_FILL.get(name, 0.5 if name.startswith("q") else 0.0)
        st[name] = np.full((int(k),), val, dtype=np.float64)
    meta.stats = {**meta.stats, ENV_STATE_KEY: st}
    return meta


def _parse_lr_schedule(raw: str):
    if not raw:
        return None
    parts = raw.split(":")
    if parts[0] != "cosine" or len(parts) not in (2, 3):
        raise SystemExit(f"--multi.lr-schedule 형식은 cosine:<최종 배수>[:<warmup>] (받은 값 {raw!r})")
    try:
        ratio = float(parts[1]); warmup = int(parts[2]) if len(parts) == 3 else 0
    except ValueError:
        raise SystemExit(f"--multi.lr-schedule 숫자를 못 읽었다 ({raw!r})") from None
    if not (math.isfinite(ratio) and 0 < ratio <= 1) or warmup < 0:
        raise SystemExit(f"--multi.lr-schedule: 0 < 최종 배수 ≤ 1, warmup ≥ 0 이어야 한다 ({raw!r})")
    return ratio, warmup


def _install_lr_schedule(ratio: float, warmup: int) -> None:
    """``make_optimizer_and_scheduler`` 를 감싸 스케줄러를 cosine(배수 1 → ratio, ``cfg.steps`` 에 걸쳐)으로 바꾼다.

    lerobot 의 ``CosineDecayWithWarmupSchedulerConfig`` 를 peak 1.0 · decay ``ratio`` 로 만들어 **배수**로 쓴다 -- LambdaLR 이
    그룹마다 자기 기준 lr(ACT 3e-5 / 백본 1e-5)에 같은 배수를 곱한다. resume 하면 lerobot 이 스케줄러 state 를 싣는다
    (같은 플래그를 다시 줘야 같은 람다가 된다 -- argv 플래그는 train_config 에 안 남는다).
    """
    from lerobot.optim.schedulers import CosineDecayWithWarmupSchedulerConfig
    inner = lerobot_train.make_optimizer_and_scheduler

    def make_optimizer_and_scheduler(cfg, policy):
        opt, old = inner(cfg, policy)
        steps = int(cfg.steps)
        sched = CosineDecayWithWarmupSchedulerConfig(
            num_warmup_steps=warmup, num_decay_steps=steps, peak_lr=1.0, decay_lr=ratio).build(opt, steps)
        base = [g.get("initial_lr", g["lr"]) for g in opt.param_groups]
        logging.info(f"lr_schedule active: cosine 배수 1.0 → {ratio:g} ({steps} step, warmup {warmup}) · "
                     f"그룹 기준 lr {[f'{b:g}' for b in base]} → 끝 {[f'{b * ratio:g}' for b in base]} · "
                     f"대체한 스케줄러 {type(old).__name__ if old is not None else '없음(정책 기본)'}")
        return opt, sched

    lerobot_train.make_optimizer_and_scheduler = make_optimizer_and_scheduler


def _load_action_query_module():
    spec = importlib.util.spec_from_file_location("smolvla_action_query", Path(__file__).with_name("smolvla_action_query.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _install_action_query_guard() -> None:
    """load hook + make_policy 뒤 verify (pretrained_path 가 있을 때). ``_install_policy_hooks`` 보다 **먼저** 건다 -- 그래야
    이 래퍼가 안쪽이 되어 「새로 붙이기」 전에 체크포인트 대비 확인을 한다."""
    aq = _load_action_query_module()
    aq.install_load_hook()
    orig = lerobot_train.make_policy

    def make_policy(*a, **kw):
        policy = orig(*a, **kw)
        src = getattr(getattr(policy, "config", None), "pretrained_path", None)
        if src:
            n = aq.verify(policy, src)
            if n:
                logging.info(f"action_query verify OK: {n} 쿼리가 체크포인트({src})와 같다")
        return policy

    lerobot_train.make_policy = make_policy


def _load_stage_heads_module():
    spec = importlib.util.spec_from_file_location("act_stage_heads", Path(__file__).with_name("act_stage_heads.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _install_stage_heads(k: int) -> None:
    """§94.63 단계별 출력 헤드 + 쿼리 오프셋 (``scripts/act_stage_heads.py``). ``k`` 가 0 이면 load hook 만 건다 --
    그래야 플래그 없이 단계 헤드 체크포인트를 resume 해도 헤드가 실리고(훅), 안 실렸으면 멈춘다(verify)."""
    sh = _load_stage_heads_module()
    sh.install_load_hook()
    if not k:
        return
    orig = lerobot_train.make_policy

    def make_policy(*a, **kw):
        policy = orig(*a, **kw)
        act = getattr(policy, "model", None)
        if act is None or not hasattr(act, "decoder_pos_embed"):
            raise SystemExit("--multi.stage-heads 는 ACT 에만 쓴다")
        fresh = sh.attach(act, k)
        for prm in (act.action_head.weight, act.action_head.bias, act.stage_query_offset):
            if not prm.requires_grad or prm.dtype != torch.float32:
                raise SystemExit(f"stage_heads: 학습 fp32 파라미터가 아니다 ({prm.dtype}, grad={prm.requires_grad})")
        src = getattr(getattr(policy, "config", None), "pretrained_path", None)
        logging.info(f"stage_heads active: K={k} · head {tuple(act.action_head.weight.shape)} · "
                     f"query offset {tuple(act.stage_query_offset.shape)} · +{sh.extra_params(act):,} params · "
                     f"{'새로 붙임 -- 원 헤드 복사·오프셋 0' if fresh else '체크포인트에서 실음'} (pretrained {src})")
        return policy

    lerobot_train.make_policy = make_policy


def _install_policy_hooks(policy_fp32: bool, vlm_lr: float | None, action_queries: int = 0) -> None:
    """``lerobot_train.make_policy``·``make_optimizer_and_scheduler`` 를 감싼다 (§94.49).

    ``make_dataset`` 을 감싸는 것과 같은 방식 -- lerobot_train 이 두 이름을 모듈 전역으로 부르므로
    호출 시점에 이 래퍼가 잡힌다. 순서는 lerobot 그대로: make_policy → (fp32 캐스트·그룹 지정) →
    make_optimizer_and_scheduler → accelerator.prepare.
    """
    import collections
    orig_policy = lerobot_train.make_policy
    orig_optim = lerobot_train.make_optimizer_and_scheduler
    want: dict = {}
    aq = _load_action_query_module() if action_queries else None  # 훅·verify 는 _install_action_query_guard 가 이미 걸었다

    def make_policy(*a, **kw):
        policy = orig_policy(*a, **kw)
        if aq is not None:
            flow = getattr(policy, "model", None)
            if flow is None or not hasattr(flow, "vlm_with_expert"):
                raise SystemExit("--multi.action-queries 는 SmolVLA 에만 쓴다")
            fresh = aq.attach(flow, action_queries)
            prm = flow.action_queries
            if not prm.requires_grad or prm.dtype != torch.float32:
                raise SystemExit(f"action_queries 가 학습 fp32 파라미터가 아니다 ({prm.dtype}, grad={prm.requires_grad})")
            logging.info(f"action_queries active: {tuple(prm.shape)} = {prm.numel():,} params "
                         f"({'새로 붙임 -- 어휘 임베딩 초기값' if fresh else '체크포인트에서 실음'}), prefix 끝 새 attention 블록")
        if policy_fp32:
            # **학습 파라미터만** fp32 로 올린다 (codex 10/12). 동결 파라미터(J37a 의 VLM 텍스트)는 원래 dtype 그대로 --
            # 그래야 J37a 가 J18 과 「갱신 정밀도만」 다르다. 혼합 dtype 은 smolvlm_with_expert 의 층별 명시 캐스트
            # (hidden_states → q_proj.weight.dtype 등)가 처리한다.
            moved, kept = collections.Counter(), collections.Counter()
            for prm in policy.parameters():
                if prm.requires_grad and prm.dtype != torch.float32:
                    moved[str(prm.dtype).replace("torch.", "")] += prm.numel()
                    prm.data = prm.data.float()
                elif not prm.requires_grad:
                    kept[str(prm.dtype).replace("torch.", "")] += prm.numel()
            bad = {str(p.dtype) for p in policy.parameters() if p.requires_grad} - {"torch.float32"}
            if bad:
                raise SystemExit(f"policy_fp32: 학습 파라미터에 fp32 가 아닌 dtype 이 남았다 {bad}")
            # resume 함정 (codex 10/12): lerobot from_pretrained 는 bf16 으로 만든 모델에 체크포인트를 **복사**한다 --
            # fp32 로 저장한 우리 체크포인트가 그 순간 bf16 으로 반올림된다. 로컬 체크포인트에서 시작하면 fp32 원본을 다시 싣는다.
            src = Path(str(getattr(getattr(policy, "config", None), "pretrained_path", "") or "")) / "model.safetensors"
            reloaded = 0
            if src.is_file():
                from safetensors import safe_open
                named = dict(policy.named_parameters())
                with safe_open(str(src), "pt") as fh:
                    for k in fh.keys():
                        prm = named.get(k)
                        if prm is not None and prm.requires_grad and fh.get_slice(k).get_dtype() == "F32":
                            prm.data.copy_(fh.get_tensor(k).to(prm.device))
                            reloaded += 1
            logging.info(f"policy_fp32 active: 학습 파라미터 {dict(moved)} → float32, 동결 {dict(kept)} 그대로 · "
                         f"fp32 원본 재적재 {reloaded} 텐서 ({src if src.is_file() else '허브 시작 -- 해당 없음'})")
        if vlm_lr is not None:
            vlm = getattr(getattr(getattr(policy, "model", None), "vlm_with_expert", None), "vlm", None)
            if vlm is None:
                raise SystemExit("--multi.vlm-lr 는 SmolVLA(policy.model.vlm_with_expert.vlm)에만 쓴다")
            ids = {id(p) for p in vlm.parameters()}
            g_vlm = [p for p in policy.parameters() if p.requires_grad and id(p) in ids]
            g_rest = [p for p in policy.parameters() if p.requires_grad and id(p) not in ids]
            if not g_vlm:
                raise SystemExit("--multi.vlm-lr: VLM 에 학습 파라미터가 없다 -- "
                                 "--policy.train_expert_only=false 를 빠뜨렸다")
            groups = [{"params": g_rest}, {"params": g_vlm, "lr": vlm_lr}]
            policy.get_optim_params = lambda: groups
            want["n"] = (sum(p.numel() for p in g_rest), sum(p.numel() for p in g_vlm))
        return policy

    def make_optimizer_and_scheduler(cfg, policy):
        opt, sched = orig_optim(cfg, policy)
        if vlm_lr is not None:
            # use_policy_training_preset=false 면 lerobot 이 get_optim_params 를 안 부른다 --
            # 그룹이 조용히 하나로 합쳐지는 것을 여기서 막는다.
            pg = opt.param_groups
            got = tuple(sum(p.numel() for p in g["params"]) for g in pg)
            if len(pg) != 2 or got != want.get("n"):
                raise SystemExit(f"vlm_lr: 옵티마이저 그룹이 의도와 다르다 (그룹 {len(pg)}개, 파라미터 {got}, "
                                 f"기대 {want.get('n')}) -- use_policy_training_preset 확인")
            base = [g.get("initial_lr", g["lr"]) for g in pg]
            if abs(base[1] - vlm_lr) > 1e-12:
                raise SystemExit(f"vlm_lr: VLM 그룹 기준 lr 이 {base[1]} (기대 {vlm_lr})")
            logging.info(f"vlm_lr active: 그룹 rest {got[0]:,} params lr={base[0]:g} · "
                         f"vlm {got[1]:,} params lr={base[1]:g} (스케줄러는 그룹별 기준 lr 에 같은 배수)")
        return opt, sched

    lerobot_train.make_policy = make_policy
    lerobot_train.make_optimizer_and_scheduler = make_optimizer_and_scheduler


def _pop_arg(name: str, default: str | None = None) -> str:
    """Remove ``--name=value`` (or ``--name value``) from argv and return the value.

    Must run before draccus parses argv, which rejects unknown arguments.
    """
    for i, arg in enumerate(sys.argv):
        if arg == name and i + 1 < len(sys.argv):
            value = sys.argv[i + 1]
            del sys.argv[i : i + 2]
            return value
        if arg.startswith(f"{name}="):
            del sys.argv[i]
            return arg.split("=", 1)[1]
    if default is None:
        raise SystemExit(f"{name} is required")
    return default


def _sanitize_stats(stats: dict, label: str) -> dict:
    """Drop non-finite entries so one bad dataset cannot poison the aggregate.

    Several hub datasets ship ``std = nan`` on the base-velocity axes -- their base never
    moved and whatever computed the stats divided by zero. ``aggregate_stats`` propagates
    that to every dataset, normalization then divides by nan, and the loss is nan from the
    first step with nothing in the logs pointing at the cause.
    """
    out = copy.deepcopy(stats)
    for key, feature in out.items():
        for name, value in feature.items():
            arr = np.asarray(value, dtype=np.float64)
            if not np.all(np.isfinite(arr)):
                n = int(np.sum(~np.isfinite(arr)))
                logging.warning(
                    f"{label}: {key}/{name} has {n} non-finite value(s); treating them as 0"
                )
                arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
            feature[name] = arr
    return out


def _floor_std(stats: dict) -> dict:
    """Give constant channels std=1 so normalization centers them instead of exploding.

    A channel that never varies (a frozen mobile base, a gripper held shut) aggregates to
    std ~ 0; dividing by that turns rounding noise into huge inputs.
    """
    out = copy.deepcopy(stats)
    for key, feature in out.items():
        if "std" not in feature:
            continue
        std = np.asarray(feature["std"], dtype=np.float64)
        flat = np.where(std < 1e-6)
        if flat[0].size:
            names = None
            logging.warning(
                f"{key}: {flat[0].size} channel(s) have no variance across the corpus"
                f" (indices {np.unique(flat[0]).tolist()}); using std=1 for them"
            )
            std = np.where(std < 1e-6, 1.0, std)
        feature["std"] = std
    return out


def _remap_stats(stats: dict, index_map: dict[str, list[int]]) -> dict:
    """Apply the per-feature column selection to the stats, matching the samples."""
    out = copy.deepcopy(stats)
    for key, idx in index_map.items():
        if key not in out:
            continue
        for stat_name, value in out[key].items():
            arr = np.asarray(value)
            if arr.ndim == 1 and arr.shape[0] > max(idx):
                out[key][stat_name] = arr[idx]
    return out


def _scale_map(entry: dict) -> dict[str, np.ndarray] | None:
    """Per-feature multiplier vector from a manifest ``scale`` block, or None."""
    spec = entry.get("scale")
    if not spec:
        return None
    vec = np.ones(16, dtype=np.float64)
    for dim, factor in spec.items():
        vec[int(dim)] = float(factor)
    return {ACTION_KEY: vec, STATE_KEY: vec}


def _scale_stats(stats: dict, scale: dict[str, np.ndarray]) -> dict:
    """Rescale the stats exactly as the samples are rescaled.

    ``count`` is a sample count, not a measurement; min/max/mean/std are all linear in the
    data and scale directly.
    """
    out = copy.deepcopy(stats)
    for key, vec in scale.items():
        if key not in out:
            continue
        for name, value in out[key].items():
            if name == "count":
                continue
            arr = np.asarray(value, dtype=np.float64)
            if arr.shape == vec.shape:
                out[key][name] = arr * vec
    return out


def _index_map(entry: dict) -> dict[str, list[int]] | None:
    """Per-feature column selection for one manifest entry, or None if it needs no fixing."""
    out = {}
    if entry.get("action_perm") == "base_first":
        out[ACTION_KEY] = BASE_FIRST_TO_BASE_LAST
    elif isinstance(entry.get("action_perm"), list):
        out[ACTION_KEY] = entry["action_perm"]
    if entry.get("state_select"):
        out[STATE_KEY] = entry["state_select"]
    elif ACTION_KEY in out:
        # state shares the action layout unless told otherwise
        out[STATE_KEY] = out[ACTION_KEY]
    return out or None


def _episode_rows(dataset: LeRobotDataset) -> pd.DataFrame:
    """Raw episode table including the ``stats/*`` columns that ``load_episodes`` drops."""
    files = sorted(glob.glob(str(Path(dataset.root) / "meta" / "episodes" / "**" / "*.parquet"),
                             recursive=True))
    return pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)


def _frame_indices(dataset: LeRobotDataset, episodes: list[int] | None,
                   bounds: MotionTable | None = None, trim: bool = False) -> np.ndarray | None:
    """Global row indices belonging to ``episodes``; ``None`` means the whole dataset.

    ``bounds`` (``motion_table`` 출력) 를 주면 **표에 없는 에피소드는 빠진다** -- 무동작
    에피소드 드롭이 여기서 실현된다. ``trim=True`` 면 각 에피소드가
    ``[max(from, t_on − TRIM_LEAD), to)`` 로 줄어든다.

    프레임 서브셋은 이 함수가 만드는 ``index_maps`` 가 전부 결정한다
    (``lengths``·``offsets``·``num_frames``·``sample_weights``·``_get_with_retry``).
    ``episodes`` 와 ``bounds`` 가 모두 ``None`` 일 때만 ``None`` 을 돌려주므로, 플래그가 없는
    기존 경로의 동작은 그대로다.
    """
    if episodes is None and bounds is None:
        return None
    rows = _episode_rows(dataset).set_index("episode_index")
    keep_eps = sorted(set(episodes) & set(rows.index)) if episodes is not None else sorted(rows.index)
    if bounds is not None:
        keep_eps = [e for e in keep_eps if int(e) in bounds]
    keep = rows.loc[keep_eps]
    spans = []
    for ep, a, b in zip(keep_eps, keep["dataset_from_index"], keep["dataset_to_index"], strict=True):
        a, b = int(a), int(b)
        if trim and bounds is not None:
            a = max(a, int(bounds[int(ep)][2]) - TRIM_LEAD)
        spans.append(np.arange(a, b, dtype=np.int64))
    return np.concatenate(spans) if spans else np.empty(0, dtype=np.int64)


def _hold_indices(bounds: MotionTable | None, frac: float) -> np.ndarray:
    """``boundary_hold`` 샘플이 될 전역 행 index -- ``trim_idle`` 이 버리는 앞쪽 정지 구간 (§94.15).

    에피소드마다 ``[from, max(from, t_on − TRIM_LEAD))`` 에서 비율 ``frac`` 만큼을 **결정적
    stride** 로 고른다: 개수는 ``floor(n·frac)``, 자리는 ``round(j / frac)`` -- ``frac=0.5`` 면
    에피소드 앞에서부터 0·2·4… (짝수 번째). 난수를 쓰지 않으므로 같은 매니페스트는 항상 같은
    집합이고, ``data_audit ⑩`` 이 같은 식으로 개수를 독립 계산해 대조한다.

    ``_frame_indices`` 와 **같은 ``bounds``** 를 쓰므로 고르는 구간이 트림 구간과 정확히
    상보적이다 (겹치는 프레임이 없다) -- ``__getitem__`` 이 전역 index 하나로 hold 여부를
    가를 수 있는 근거가 이것이다.
    """
    if not bounds or frac <= 0:
        return np.empty(0, dtype=np.int64)
    out = []
    for ep in sorted(bounds):
        frm, _to, t_on, _t_last = (int(x) for x in bounds[ep])
        n = max(frm, t_on - TRIM_LEAD) - frm          # 트림이 버리는 프레임 수
        if n <= 0:
            continue
        m = int(n * float(frac) + 1e-9)               # 그 중 쓰는 개수
        if m <= 0:
            continue
        sel = np.unique(np.round(np.arange(m, dtype=np.float64) / float(frac)).astype(np.int64))
        out.append(frm + sel[sel < n])
    return np.concatenate(out) if out else np.empty(0, dtype=np.int64)


def progress_values(t: int, k: int, span: tuple[int, int, int, int],
                    start: float = 0.0) -> np.ndarray:
    """프레임 ``t`` 에서 시작하는 길이 ``k`` 청크의 진행도 ``p ∈ [start, 1]``.

    ``span`` = ``(from, to, t_on_abs, t_last_abs)`` (``motion_table`` 한 항목). 청크 인덱스는
    lerobot 과 **같은 규칙**으로 에피소드 끝(``to-1``)에 클램프하므로, 패딩 칸은
    ``to-1 ≥ t_last`` 라 자동으로 1 이 된다 -- 「끝에 도달했으면 완료」 가 그대로 감독된다.

    ``start`` (매니페스트 ``progress_start``) 는 **이 에피소드 집합이 전체 단계의 중간부터
    시작한다**는 뜻이다: ``p = start + (1 − start)·raw_p``. 한 repo 안에 「단계 전체」 와
    「단계 뒷부분만」 이 섞여 있을 때(새 task06 의 task_index 0 / 1) 같은 장면이 두 라벨을
    갖는 충돌을 막는다 -- 뒷부분만 녹화된 항목은 p 가 0 이 아니라 그 지점의 비율에서 출발한다.

    순수 함수로 떼어 둔 이유: ``data_audit`` 이 영상 디코딩 없이 수천 프레임의 p 분포를
    확인할 때 ``__getitem__`` 과 같은 식을 써야 한다.
    """
    frm, to, t_on, t_last = (int(x) for x in span)
    tk = np.minimum(t + np.arange(k, dtype=np.int64), to - 1)
    raw = np.clip((tk - t_on) / max(t_last - t_on, 1), 0.0, 1.0)
    return float(start) + (1.0 - float(start)) * raw


def _flat_floats(value) -> np.ndarray:
    """Read one stats cell into a flat float array without letting numpy guess.

    The episode parquet nests every element in its own one-element array --
    ``array([array([0.435])], dtype=object)`` for each image channel. Handing that to
    ``np.asarray(..., dtype=float)`` works today but emits a DeprecationWarning per cell and
    is slated to become an error, so unwrap it explicitly. Nesting is walked to any depth
    rather than assuming one level, and nothing is dropped.
    """
    arr = np.asarray(value)
    if arr.dtype != object:
        return arr.astype(np.float64).ravel()
    out: list[float] = []
    pending = list(arr.ravel())
    while pending:
        item = np.asarray(pending.pop(0))
        if item.dtype == object:
            pending = list(item.ravel()) + pending
        else:
            out.extend(item.astype(np.float64).ravel().tolist())
    return np.asarray(out, dtype=np.float64)


def _subset_stats(dataset: LeRobotDataset, episodes: list[int]) -> dict:
    """Normalization stats over the selected episodes only.

    Whole-dataset stats would be wrong here: ``task9-close-fridge-door`` keeps 1 episode out
    of 1897, and the 1896 discarded ones have a frozen base, so their std for the base axes
    is ~0. Normalizing by that blows the base channels up.
    """
    rows = _episode_rows(dataset)
    rows = rows[rows["episode_index"].isin(set(episodes))]
    stat_cols = [c for c in rows.columns if c.startswith("stats/")]
    keys = sorted({c.split("/")[1] for c in stat_cols})
    wanted = ("min", "max", "mean", "std", "count")

    per_episode = []
    for _, row in rows.iterrows():
        entry = {}
        for key in keys:
            got = {}
            for name in wanted:
                col = f"stats/{key}/{name}"
                if col not in rows.columns:
                    continue
                # lerobot validates shapes strictly: count is (1,), image stats are (3,1,1).
                # The parquet stores them nested, so unwrap and reshape rather than let
                # aggregation fail and silently fall back to whole-dataset stats.
                arr = _flat_floats(row[col])
                if name == "count":
                    arr = arr.reshape(1)
                elif "image" in key:
                    arr = arr.reshape(3, 1, 1)
                else:
                    arr = np.atleast_1d(arr)
                got[name] = arr
            if len(got) == len(wanted):
                entry[key] = got
        per_episode.append(entry)

    try:
        return aggregate_stats(per_episode)
    except Exception as exc:  # pragma: no cover - stats schema drift
        logging.warning(f"{dataset.repo_id}: per-episode stats aggregation failed ({exc});"
                        " falling back to whole-dataset stats")
        return dataset.meta.stats


def rel_eef_action_values(dataset: LeRobotDataset, frames: np.ndarray, chunk: int,
                          n_target: int = REL_EEF_STATS_T, want_values: bool = False) -> dict:
    """상대 EEF action 팔 12칸 ``[left 6, right 6]`` 의 통계 (``action_space="rel_eef"`` 정규화용).

    parquet 1회 패스 (``odometry_table``·``motion_table`` 과 같은 방식). ``frames`` 는 샘플러가 보는 전역
    index (``index_maps`` 코어) -- 그 중 결정적 stride 로 약 ``n_target`` 개 t 를 고르고 (난수 없음), t 마다
    k=0..chunk-1 의 목표 ``action[min(t+k, ep_to−1)]`` 를 ``q0 = state[t]`` 기준으로 바꿔 전부 모은다
    (lerobot 의 에피소드 끝 클램프와 같은 규칙 -- ``lerobot_dataset.py:911-925``). 행이 겹쳐 녹화된 에피소드
    (GIST task4 ep1045) 때문에 **전역 index 로 중복을 지운다**. 반환: mean/std/min/max (12,) float64,
    ``n_t``·``stride``·``max_rot_deg``·``max_dp_m``·``seconds``, ``want_values`` 면 ``values`` (N·K, 12) float32.
    """
    t0 = time.time()
    kin = _eef_kin()
    files = sorted(glob.glob(str(Path(dataset.root) / "data" / "**" / "*.parquet"), recursive=True))
    df = pd.concat([pd.read_parquet(f, columns=["index", STATE_KEY, ACTION_KEY]) for f in files])
    df = df.drop_duplicates("index").sort_values("index")
    gi = df["index"].to_numpy().astype(np.int64)
    n = int(gi.max()) + 1
    S = np.full((n, 13), np.nan)
    A = np.full((n, 13), np.nan)
    S[gi] = np.stack(df[STATE_KEY].to_numpy())[:, :13].astype(np.float64)
    A[gi] = np.stack(df[ACTION_KEY].to_numpy())[:, :13].astype(np.float64)
    del df
    ep_to = np.zeros(n, dtype=np.int64)
    rows = _episode_rows(dataset)
    for a, b in zip(rows["dataset_from_index"], rows["dataset_to_index"], strict=True):
        ep_to[int(a):int(b)] = int(b)
    frames = np.asarray(frames, dtype=np.int64)
    stride = max(1, len(frames) // max(int(n_target), 1))
    ts = frames[::stride]
    if len(ts) == 0 or ts.max() >= n or (ep_to[ts] <= ts).any():
        raise SystemExit(f"{dataset.repo_id}: rel_eef 통계 -- 프레임 index 가 에피소드 표 밖이다")
    tk = np.minimum(ts[:, None] + np.arange(int(chunk), dtype=np.int64)[None, :], ep_to[ts][:, None] - 1)
    arm_cols = [c for a0, a1 in kin.ARM_SLICES for c in range(a0, a1)]
    q0_all, qk_all = S[ts][:, arm_cols], A[tk][..., arm_cols]
    if not (np.isfinite(q0_all).all() and np.isfinite(qk_all).all()):
        raise SystemExit(f"{dataset.repo_id}: rel_eef 통계 -- parquet 에 빈 index 가 있다 (state/action NaN)")
    worst = float(max(np.abs(q0_all).max(), np.abs(qk_all).max()))
    if worst > REL_EEF_MAX_ABS_RAD:
        raise SystemExit(f"{dataset.repo_id}: rel_eef -- 팔 관절 |값| 최대 {worst:.3f} > {REL_EEF_MAX_ABS_RAD} "
                         f"(라디안이 아니다? eef_kin 은 라디안 FK 다)")
    # 청크가 겹쳐 같은 목표 프레임이 ~K/stride 번 나온다 -- FK 를 **목표 프레임마다 한 번만** 하고 합친다
    # (kin.relative 를 (t, k) 쌍마다 부르면 데이터셋당 ~20 s, 27셋 ~10 분 × 랭크 2회). 합치는 식은
    # kin.relative 와 같은 [R0ᵀ(p_k − p0), rotvec(R0ᵀ R_k)] 이고, 첫 배치를 kin.relative 와 직접 대조한다.
    uniq, inv = np.unique(tk, return_inverse=True)
    inv = inv.reshape(tk.shape)
    fk0 = [kin.fk(q0_all[:, 6 * j:6 * j + 6]) for j in range(len(kin.ARM_SLICES))]
    fkk = [kin.fk(A[uniq][:, [c for c in range(a0, a1)]]) for a0, a1 in kin.ARM_SLICES]
    s1 = np.zeros(12)
    s2 = np.zeros(12)
    lo = np.full(12, np.inf)
    hi = np.full(12, -np.inf)
    cnt = 0
    max_rot = max_dp = 0.0
    keep = [] if want_values else None
    for b0 in range(0, len(ts), 1024):
        parts = []
        sl = slice(b0, b0 + 1024)
        for j in range(len(kin.ARM_SLICES)):
            R0, p0 = fk0[j][0][sl], fk0[j][1][sl]
            Rk, pk = fkk[j][0][inv[sl]], fkk[j][1][inv[sl]]           # (B, K, 3, 3), (B, K, 3)
            R0t = np.swapaxes(R0, -1, -2)[:, None, :, :]
            dp = np.einsum("...ij,...j->...i", R0t, pk - p0[:, None, :])
            parts.append(np.concatenate([dp, kin.rotvec_from_matrix(R0t @ Rk)], -1))
            if b0 == 0:
                ref = kin.relative(q0_all[sl, 6 * j:6 * j + 6], qk_all[sl, :, 6 * j:6 * j + 6])
                if not np.allclose(parts[-1], ref, rtol=0.0, atol=1e-9):
                    raise SystemExit(f"{dataset.repo_id}: rel_eef 통계 -- FK 재사용 경로가 eef_kin.relative 와 다르다 "
                                     f"(최대 |차| {np.abs(parts[-1] - ref).max():.3g})")
        v = np.concatenate(parts, -1).reshape(-1, 12)
        s1 += v.sum(0)
        s2 += (v * v).sum(0)
        lo = np.minimum(lo, v.min(0))
        hi = np.maximum(hi, v.max(0))
        cnt += len(v)
        max_rot = max(max_rot, float(np.linalg.norm(v[:, 3:6], axis=-1).max()),
                      float(np.linalg.norm(v[:, 9:12], axis=-1).max()))
        max_dp = max(max_dp, float(np.linalg.norm(v[:, 0:3], axis=-1).max()),
                     float(np.linalg.norm(v[:, 6:9], axis=-1).max()))
        if keep is not None:
            keep.append(v.astype(np.float32))
    mean = s1 / cnt
    std = np.sqrt(np.maximum(s2 / cnt - mean * mean, 0.0))
    out = {"mean": mean, "std": std, "min": lo, "max": hi, "n_t": int(len(ts)), "stride": int(stride),
           "n_values": int(cnt), "max_rot_deg": float(np.degrees(max_rot)), "max_dp_m": max_dp,
           "seconds": time.time() - t0}
    if keep is not None:
        out["values"] = np.concatenate(keep)
    return out


def _rel_eef_action_stats(stats: dict, rel: dict) -> dict:
    """action 통계의 팔 12칸(``ARM``)을 상대 EEF 값으로 바꾼다. ``count``·그리퍼·베이스 칸은 그대로.

    ``count`` 를 바꾸지 않는 이유: ``aggregate_stats`` 가 그 count 로 데이터셋을 가중하므로, 바꾸면 그리퍼·
    베이스 칸의 집계 가중까지 달라진다 (``stats_by_weight`` 의 ``_share_counts`` 는 이 뒤에 걸린다).
    ``q*`` 키가 있으면 같이 바꾼다 (``rel`` 에 ``values`` 가 있어야 한다) -- 남겨 두면 관절 분위수가 된다.
    """
    out = copy.deepcopy(stats)
    st = out[ACTION_KEY]
    new = {k: rel[k] for k in ("mean", "std", "min", "max")}
    for q in [k for k in st if k.startswith("q") and k[1:].isdigit()]:
        if "values" not in rel:
            raise SystemExit(f"rel_eef: action 통계에 {q} 가 있는데 분위수를 계산할 값이 없다")
        new[q] = np.quantile(rel["values"], float(q[1:]) / 100.0, axis=0)
    for key, vec in new.items():
        if key in st:
            arr = np.asarray(st[key], dtype=np.float64).copy()
            arr[ARM] = vec
            st[key] = arr
    return out


class ConcatLeRobotDataset(torch_data.Dataset):
    """Several ``LeRobotDataset`` objects presented as one, with per-dataset column fixes.

    Only what ``lerobot_train`` touches is reproduced: ``__getitem__``/``__len__``,
    ``num_frames``, ``num_episodes``, and a ``meta`` carrying merged stats. The features,
    fps and camera keys are taken from the first dataset -- callers must pass datasets that
    agree on those (the manifest builder checks this).
    """

    def __init__(
        self,
        datasets: list[LeRobotDataset],
        perms: list[list[int] | None],
        episode_sets: list[list[int] | None] | None = None,
        scales: list[dict | None] | None = None,
        tasks: list[list[str] | None] | None = None,
        base_modes: list[str] | None = None,
        action_modes: list[str] | None = None,
        onehots: list | None = None,
        flags: list[dict] | None = None,
        progress_starts: list[float] | None = None,
        env_stage_token: bool = False,
        image_dropout: dict | None = None,
        boundary_hold: list[float] | None = None,
        stat_shares: list[float] | None = None,
        state_dropout: dict | None = None,
        action_space: str = "joint",
        state_free: bool = False,
    ):
        self.datasets = datasets
        # 상대 EEF 행동공간 · state 입력 제거 (모듈 docstring ``action_space``). ``_build_meta`` 가 __init__ 끝에서
        # 돌기 때문에 생성자로 받는다. 기본값이면 아래 분기가 전부 꺼져 동작이 도입 전과 같다.
        self.action_space = str(action_space)
        self.state_free = bool(state_free)
        self.joint_action_stats: dict | None = None
        self.rel_eef_info: list[dict] = []
        # §94.62 팔 state 드롭아웃. ``DATA_FLAGS`` 에 넣지 않는 이유는 아래 env_stage_token 과 같다.
        # 채움 벡터는 통계가 생긴 뒤(``_build_meta``) __init__ 끝에서 만든다.
        self.state_dropout = dict(state_dropout) if state_dropout else None
        # 6라운드 후보 ``stats_by_weight`` (§94.48). ``None`` 이면 통계는 예전처럼 프레임 수 가중.
        # ``_build_meta`` 가 __init__ 끝에서 돌기 때문에 속성으로 나중에 붙이지 않고 생성자로 받는다.
        self.stat_shares = list(stat_shares) if stat_shares else None
        # 2라운드 플래그 (§94.7). ``DATA_FLAGS`` 에 넣지 않는다 -- 그 묶음은 ``any_flag`` 로
        # trim/progress 호환 검사와 action 폭 assert 를 켜므로, 여기 끼우면 「플래그 없을 때
        # 기존과 완전히 같다」 가 깨진다. 같은 값 검사는 build_dataset 이 따로 한다.
        self.env_stage_token = bool(env_stage_token)
        # 3라운드 후보 영상 드롭아웃 (§94.10). ``DATA_FLAGS`` 에 넣지 않는 이유는 위와 같다.
        # 해석(키 순서·``all``)은 ``image_keys`` 가 정해진 뒤 __init__ 끝에서 한다.
        self.image_dropout = dict(image_dropout) if image_dropout else None
        # 4라운드 후보 경계 충돌 샘플 (§94.15). 같은 이유로 ``DATA_FLAGS`` 에 넣지 않는다.
        self.boundary_hold = ([float(x or 0.0) for x in boundary_hold] if boundary_hold
                              else [0.0] * len(datasets))
        self.flags = flags or [{} for _ in datasets]
        self.progress_starts = (list(progress_starts) if progress_starts
                                else [0.0] * len(datasets))
        self.onehots = onehots or [None] * len(datasets)
        self.base_modes = base_modes or ["vel"] * len(datasets)
        self.action_modes = action_modes or ["vel"] * len(datasets)
        # odom 테이블은 state·action 중 **하나라도** odom 이면 필요하다
        need = ["odom" if "odom" in (a, b) else "vel"
                for a, b in zip(self.base_modes, self.action_modes, strict=True)]
        tables = [odometry_table(d) if m == "odom" else (None, None)
                  for d, m in zip(datasets, need, strict=True)]
        self.odom = [t[0] for t in tables]
        self.odom_last = [t[1] for t in tables]
        self.perms = perms
        self.scales = scales or [None] * len(datasets)
        self.episode_sets = episode_sets or [None] * len(datasets)

        # 동작 라벨 표는 trim_idle·progress 중 하나라도 켜졌을 때만 만든다 (parquet 1회 패스).
        # 표에서 드롭된 에피소드는 episode_sets 에서도 뺀다 -- 그래야 num_episodes·
        # _subset_stats·_concat_episodes 가 자동으로 같은 집합을 본다.
        # ``dropped`` 는 **데이터셋 index 로 정렬된 리스트**다 -- 같은 repo_id 를 두 항목으로
        # 나눠 넣는 경우(progress_start) repo_id 키로는 서로 덮어쓴다.
        self.bounds: list[MotionTable | None] = []
        self.dropped: list[list[int]] = []
        self.untrimmed: list[int | None] = []
        cache: dict[str, MotionTable] = {}
        for i, d in enumerate(datasets):
            f = self.flags[i]
            if not (f.get("trim_idle") or f.get("progress")):
                self.bounds.append(None)
                self.untrimmed.append(None)
                self.dropped.append([])
                continue
            # 같은 root 를 두 항목으로 나눠 넣을 수 있으므로 parquet 패스를 root 로 캐시한다.
            # 라벨은 에피소드마다 독립이라 전체 표를 한 번 만들고 항목별로 걸러도 같다.
            key = str(Path(d.root).resolve())
            if key not in cache:
                cache[key] = motion_table(d, None)
            full = cache[key]
            eps = self.episode_sets[i]
            if eps is None:
                if full.corrupt:
                    raise SystemExit(f"{d.repo_id}: 매니페스트가 전체 에피소드를 쓰는데 손상 에피소드가 있다 {full.corrupt}")
                table = MotionTable(full, dropped=full.dropped)
            else:
                want = {int(e) for e in eps}
                bad = {e: r for e, r in full.corrupt.items() if e in want}
                if bad:
                    raise SystemExit(f"{d.repo_id}: 매니페스트가 고른 에피소드가 손상됐다 {bad}")
                table = MotionTable({e: v for e, v in full.items() if e in want},
                                    dropped=[e for e in full.dropped if e in want])
                if not table:
                    raise SystemExit(f"{d.repo_id}: 고른 에피소드에 동작이 있는 것이 없다")
            self.bounds.append(table)
            self.untrimmed.append(int(sum(int(to) - int(frm) for frm, to, _, _ in table.values())))
            self.dropped.append(list(table.dropped))
            self.episode_sets[i] = sorted(table)

        self.index_maps = [
            _frame_indices(d, eps, b, bool(f.get("trim_idle")))
            for d, eps, b, f in zip(datasets, self.episode_sets, self.bounds, self.flags,
                                    strict=True)
        ]
        # ── 4라운드 후보: ``boundary_hold`` (§94.15). 트림이 버린 앞쪽 정지 프레임을 **그
        # 데이터셋 풀의 꼬리에** 덧붙인다. 앞쪽(코어)은 손대지 않으므로 ``index_maps[i][0]``
        # (트림 경계)·``_probe_image_size``·``_concat_episodes`` 의 span 이 모두 그대로다.
        self.core_lengths = [len(m) if m is not None else len(d)
                             for m, d in zip(self.index_maps, datasets, strict=True)]
        self.hold_counts = [0] * len(datasets)
        self.hold_rows: list[frozenset[int] | None] = [None] * len(datasets)
        # 재라벨할 「직전 단계」 색인 (0-based). 단계 1(색인 0)의 직전은 K−1 = 체인의 끝.
        self.hold_prev: list[int | None] = [None] * len(datasets)
        for i, frac in enumerate(self.boundary_hold):
            if frac <= 0:
                continue
            o = self.onehots[i]
            if not o:
                raise SystemExit(f"{datasets[i].repo_id}: boundary_hold 는 task_onehot 이 "
                                 f"있어야 한다 (직전 단계로 재라벨할 원핫이 없다)")
            hold = _hold_indices(self.bounds[i], frac)
            if not len(hold):
                continue
            self.index_maps[i] = np.concatenate([self.index_maps[i], hold])
            self.hold_rows[i] = frozenset(int(x) for x in hold)
            self.hold_counts[i] = int(len(hold))
            o = self.onehots[i]
            self.hold_prev[i] = (int(o[0]) - 1) % int(o[1])
        self.lengths = [len(m) if m is not None else len(d)
                        for m, d in zip(self.index_maps, datasets, strict=True)]
        self.offsets = np.cumsum([0] + self.lengths)

        self.num_frames = int(self.offsets[-1])
        self.num_episodes = sum(
            len(eps) if eps is not None else d.num_episodes
            for d, eps in zip(datasets, self.episode_sets, strict=True)
        )
        self.skipped = [0] * len(datasets)
        self.tasks = tasks or [None] * len(datasets)
        self._rng = random.Random(0)
        self.image_keys = list(datasets[0].meta.video_keys)
        # ── 영상 드롭아웃 해석 (§94.10). 동전을 뽑는 **횟수와 순서를 결정적으로** 고정한다 --
        # ``image_keys`` 순서로 키당 한 번, ``all`` 이면 전체에 한 번. 플래그가 없으면
        # 둘 다 비어 있어 ``__getitem__`` 이 ``_rng`` 를 **한 번도** 건드리지 않는다.
        self._drop_all: float | None = None
        self._drop_keys: list[tuple[str, float]] = []
        if self.image_dropout:
            if IMAGE_DROPOUT_ALL in self.image_dropout:
                self._drop_all = float(self.image_dropout[IMAGE_DROPOUT_ALL])
            else:
                self._drop_keys = [(k, float(self.image_dropout[k]))
                                   for k in self.image_keys if k in self.image_dropout]
        self.target_hw = self._probe_image_size(0)
        self.resize_from = {}
        for i in range(1, len(datasets)):
            hw = self._probe_image_size(i)
            if hw != self.target_hw:
                self.resize_from[i] = hw
                logging.warning(
                    f"{datasets[i].repo_id}: images decode as {hw}, resizing to"
                    f" {self.target_hw} to match the rest"
                )
        self.meta = self._build_meta()
        # ── 팔 state 드롭아웃 해석 (§94.62). 채움 = **정규화기가 쓸 집계 mean** 의 그 칸 -- float32
        # 로 정규화기(``to_tensor`` float32)와 같은 반올림이라 ``(x − mean)/std`` 가 정확히 0 이다.
        # mask_state_dims 는 뒤에서 std 만 바꾸므로 mean 은 이 값 그대로 저장된다.
        # 플래그가 없으면 ``_sdrop_p`` 가 None 이라 ``__getitem__`` 이 동전 RNG 를 만들지도 않는다.
        self._sdrop_p: float | None = None
        self._sdrop_dims: list[int] = []
        self._sdrop_fill: torch.Tensor | None = None
        # 전용 동전 RNG -- 프로세스(워커)마다 지연 초기화한다 (``_sdrop_coin``). 만든 pid 를 같이 둔다.
        self._sdrop_rng: random.Random | None = None
        self._sdrop_pid: int | None = None
        if self.state_dropout:
            self._sdrop_p = float(self.state_dropout["p"])
            self._sdrop_dims = list(STATE_DROPOUT_DIMS[self.state_dropout["dims"]])
            mean = np.asarray(self.meta.stats[STATE_KEY]["mean"], dtype=np.float64)
            self._sdrop_fill = torch.as_tensor(mean[self._sdrop_dims], dtype=torch.float32)

    def _sdrop_coin(self) -> float:
        """state_dropout 동전 하나. RNG 는 **프로세스마다** 처음 쓸 때 만든다 (pid 가 바뀌면 다시).

        시드 = ``torch.initial_seed()`` + rank. DataLoader 는 이터레이터를 만들 때마다 base seed 를 새로 뽑고
        워커마다 ``base + worker_id`` 를 주므로 워커·recycle 마다 열이 갈린다. 그 base seed 는 메인 프로세스의
        torch RNG 에서 나오는데 lerobot ``set_seed`` → accelerate ``set_seed(seed)`` 가 ``device_specific=False``
        라 rank 마다 같은 seed 다 -- 그래서 rank(``RANK``, torchrun/accelerate launch 가 넣는다)를 섞는다.
        문자열 시드는 sha512 로 해시돼(``random.seed`` version 2) PYTHONHASHSEED 와 무관하게 결정적이다.
        """
        pid = os.getpid()
        if self._sdrop_rng is None or self._sdrop_pid != pid:
            rank = os.environ.get("RANK") or os.environ.get("LOCAL_RANK") or "0"
            self._sdrop_rng = random.Random(f"state_dropout:{torch.initial_seed()}:{rank}")
            self._sdrop_pid = pid
        return self._sdrop_rng.random()

    def _probe_image_size(self, ds_idx: int) -> tuple[int, int]:
        index_map = self.index_maps[ds_idx]
        local = int(index_map[0]) if index_map is not None else 0
        sample = self.datasets[ds_idx][local]
        return tuple(sample[self.image_keys[0]].shape[-2:])

    def _build_meta(self):
        # Shallow copy: assigning here must not disturb datasets[0]'s own lookups.
        meta = copy.copy(self.datasets[0].meta)
        stats = []
        joint_stats = []
        for i, (d, p, eps) in enumerate(
            zip(self.datasets, self.perms, self.episode_sets, strict=True)
        ):
            st = _subset_stats(d, eps) if eps is not None else d.meta.stats
            st = _sanitize_stats(st, d.repo_id)
            if p:
                st = _remap_stats(st, p)
            if self.scales[i] is not None:
                st = _scale_stats(st, self.scales[i])
            if self.base_modes[i] == "zero":
                # 베이스 칸 없이 녹화된 14D state 를 16D 로 맞춘다 (no-op when already 16D).
                st = _pad_state_stats(st, d.repo_id)
            # odom 통계는 **코어 프레임만** 본다 -- boundary_hold 꼬리는 같은 에피소드의
            # 앞쪽 프레임을 되살린 것이라, 넣으면 그 몇 프레임이 통계에서 두 번 세어진다.
            # (프레임 서브셋이 아니라 통계라서 자르는 쪽이 「플래그 없을 때와 같다」 를 지킨다)
            rows = (self.index_maps[i][:self.core_lengths[i]]
                    if self.index_maps[i] is not None else slice(None))
            if self.base_modes[i] == "odom":
                st = _base_state_stats(st, "odom", self.odom[i][rows])
            else:
                st = _base_state_stats(st, self.base_modes[i], None)
            if self.action_modes[i] == "odom":
                # action 목표는 odom[t] + vel[t]/fps 이므로 분포가 odom 과 거의 같다.
                # 한 스텝(최대 0.037 rad)만큼 차이 나는데 std 대비 작아 odom 통계를 쓴다.
                st = _base_action_stats(st, "odom", self.odom[i][rows])
            if self.action_space == "rel_eef":
                # 관절 공간 원본은 joint_action_stats.json 용으로 따로 둔다 (같은 count·share 가중).
                joint_stats.append({ACTION_KEY: copy.deepcopy(st[ACTION_KEY])})
                frames = (self.index_maps[i][:self.core_lengths[i]] if self.index_maps[i] is not None
                          else np.arange(len(d), dtype=np.int64))
                chunk = len(d.delta_indices[ACTION_KEY])
                if list(d.delta_indices[ACTION_KEY]) != list(range(chunk)):
                    raise SystemExit(f"{d.repo_id}: rel_eef 는 action delta 가 0..K-1 이어야 한다 "
                                     f"({list(d.delta_indices[ACTION_KEY])[:5]}...)")
                rel = rel_eef_action_values(d, frames, chunk, want_values=any(
                    k.startswith("q") and k[1:].isdigit() for k in st[ACTION_KEY]))
                self.rel_eef_info.append({k: v for k, v in rel.items() if k != "values"})
                st = _rel_eef_action_stats(st, rel)
            if self.stat_shares is not None:
                st = _share_counts(st, self.stat_shares[i] * self.num_frames)
                if self.action_space == "rel_eef":
                    joint_stats[-1] = _share_counts(joint_stats[-1], self.stat_shares[i] * self.num_frames)
            stats.append(st)
        meta.stats = _floor_std(aggregate_stats(stats))
        if self.action_space == "rel_eef":
            self.joint_action_stats = _floor_std(aggregate_stats(joint_stats))[ACTION_KEY]
        if self.stat_shares is not None:
            logging.info("stats_by_weight active: 정규화 통계 count = 샘플링 몫 × 총 프레임 "
                         "(옛 count 몫 → 기대 샘플 몫) " + " ".join(
                             f"{d.repo_id.split('/')[-1][:24]}={n / max(self.num_frames, 1):.3f}→{w:.3f}"
                             for d, n, w in zip(self.datasets, self.lengths, self.stat_shares,
                                                strict=True)))
        meta.info = {
            **self.datasets[0].meta.info,
            "total_episodes": self.num_episodes,
            "total_frames": self.num_frames,
        }
        meta.episodes = self._concat_episodes()
        if self.onehots[0]:
            meta = _task_onehot_meta(meta, int(self.onehots[0][1]))
        if self.flags[0].get("progress"):
            meta = _extend_feature_meta(meta, ACTION_KEY, ["progress"], PROGRESS_FILL)
        if self.env_stage_token:
            meta = _env_stage_meta(meta, int(self.onehots[0][1]))
        if self.state_free:
            # **맨 마지막** -- ``_env_stage_meta`` 가 state 통계의 count 를 복사해 간다.
            # features 에서 빠지면 ``make_policy`` 가 robot_state_feature 없는 ACT 를 만든다 (투영층·토큰 없음).
            info = copy.deepcopy(meta.info)
            info["features"].pop(STATE_KEY, None)
            meta.info = info
            meta.stats = {k: v for k, v in meta.stats.items() if k != STATE_KEY}
        return meta

    def _concat_episodes(self):
        """Concatenate the episode tables, shifting the frame-index columns per dataset.

        Only needed by ``EpisodeAwareSampler`` (policies with ``drop_n_last_frames``);
        built anyway so the meta is not quietly wrong. Falls back to the first table if the
        schemas do not line up, which would only affect that sampler.
        """
        tables = []
        try:
            for i, d in enumerate(self.datasets):
                offset = int(self.offsets[i])
                ep = d.meta.episodes
                eps = self.episode_sets[i]
                if eps is not None:
                    keep = set(eps)
                    ep = ep.filter(lambda row, k=keep: row["episode_index"] in k)
                # Selected episodes are laid out back to back in the compacted index space,
                # so their spans are the running sum of their own lengths -- the original
                # from/to values no longer apply once episodes are dropped.
                b = self.bounds[i]
                if b is not None and self.flags[i].get("trim_idle"):
                    # 트림된 길이를 써야 한다. 안 그러면 이 표의 span 이 index_maps 와
                    # 어긋나 EpisodeAwareSampler 가 다른 프레임을 가리킨다.
                    lengths = [int(t) - max(int(f), int(b[int(e)][2]) - TRIM_LEAD)
                               for e, f, t in zip(ep["episode_index"], ep["dataset_from_index"],
                                                  ep["dataset_to_index"], strict=True)]
                else:
                    lengths = [t - f for f, t in zip(ep["dataset_from_index"],
                                                     ep["dataset_to_index"], strict=True)]
                starts = np.cumsum([0] + lengths[:-1]) + offset
                ep = ep.remove_columns(["dataset_from_index", "dataset_to_index"])
                ep = ep.add_column("dataset_from_index", [int(x) for x in starts])
                ep = ep.add_column("dataset_to_index",
                                   [int(x + n) for x, n in zip(starts, lengths, strict=True)])
                tables.append(ep)
            common = set.intersection(*(set(t.column_names) for t in tables))
            tables = [t.select_columns(sorted(common)) for t in tables]
            return hf_datasets.concatenate_datasets(tables)
        except Exception as exc:  # pragma: no cover - schema drift across dataset versions
            logging.warning(f"episode table concat failed ({exc}); EpisodeAwareSampler unavailable")
            return self.datasets[0].meta.episodes

    def __len__(self) -> int:
        return self.num_frames

    def __getitem__(self, idx: int):
        ds_idx = int(np.searchsorted(self.offsets, idx, side="right") - 1)
        item = self._get_with_retry(ds_idx, idx - int(self.offsets[ds_idx]))
        if ds_idx in self.resize_from:
            for key in self.image_keys:
                if key in item:
                    img = item[key]
                    flat = img.reshape(-1, *img.shape[-3:])
                    flat = F.interpolate(flat, size=self.target_hw, mode="bilinear",
                                         align_corners=False)
                    item[key] = flat.reshape(*img.shape[:-2], *self.target_hw)

        index_map = self.perms[ds_idx]
        if index_map:
            for key, idx in index_map.items():
                if key in item:
                    item[key] = item[key].index_select(-1, torch.as_tensor(idx))

        choices = self.tasks[ds_idx]
        if choices:
            item["task"] = choices[0] if len(choices) == 1 else self._rng.choice(choices)

        scale = self.scales[ds_idx]
        if scale:
            for key, vec in scale.items():
                if key in item:
                    item[key] = item[key] * torch.as_tensor(vec, dtype=item[key].dtype)

        mode = self.base_modes[ds_idx]
        if mode != "vel" and STATE_KEY in item:
            odom = self.odom[ds_idx][int(item["index"])] if mode == "odom" else None
            item[STATE_KEY] = apply_base_state(item[STATE_KEY], mode, odom)

        # ── §94.62 팔 state 드롭아웃. base_state 뒤(14D 녹화도 16D 가 된 뒤)·원핫 앞이라 원핫 꼬리는
        # 손대지 않는다. 동전은 키 존재 여부와 무관하게 샘플마다 한 번 뽑는다 (난수열을 결정적으로).
        # 동전은 전용 RNG(``_sdrop_coin``) -- ``_rng`` 를 쓰지 않으므로 task·재시도·image_dropout 동전 열은 그대로다.
        # boundary_hold 샘플에도 적용한다 -- 모듈 docstring 참조. 공유 헬퍼(apply_base_state 등)에
        # 넣지 않는 이유: 채점 도구가 그 함수를 같이 쓰므로 거기 넣으면 채점에 샌다.
        if self._sdrop_p is not None:
            if self._sdrop_coin() < self._sdrop_p and STATE_KEY in item:
                st = item[STATE_KEY].clone()
                st[..., self._sdrop_dims] = self._sdrop_fill.to(st.dtype)
                item[STATE_KEY] = st

        amode = self.action_modes[ds_idx]
        if amode != "vel" and ACTION_KEY in item:
            # action 은 delta_timestamps 때문에 (K, 16) 청크다. 프레임 t 에서 시작하므로
            # odom 의 t..t+K-1 행이 필요하다.
            t = int(item["index"])
            k = item[ACTION_KEY].shape[0] if item[ACTION_KEY].ndim > 1 else 1
            # **에피소드 경계에서 자른다.** lerobot 은 청크 질의를 에피소드로 클램프하고
            # action_is_pad 를 세우지만 odom 조회에는 그 클램프가 없다 -- 안 자르면
            # 패딩 스텝이 다음 에피소드의 odom(0 재시작)을 읽어 목표가 57° 점프한다.
            end = int(self.odom_last[ds_idx][t])
            rows = self.odom[ds_idx][t: min(t + k, end + 1)]
            item[ACTION_KEY] = apply_base_action(
                item[ACTION_KEY], amode, rows, float(self.datasets[ds_idx].meta.fps))
        # ── 상대 EEF 행동공간. base_action 뒤(16 레이아웃·라디안)·원핫 앞 -- 참조 q0 는 지금 state 의 팔 칸이다
        # (state_dropout 은 같이 못 쓰므로 드롭아웃 전 원래 값). 그리퍼·베이스·pad 꼬리는 그대로.
        if self.action_space == "rel_eef" and ACTION_KEY in item:
            item[ACTION_KEY] = apply_rel_eef_action(item[ACTION_KEY], item[STATE_KEY])
        if self.onehots[ds_idx] and STATE_KEY in item:
            item[STATE_KEY] = apply_task_onehot(item[STATE_KEY], self.onehots[ds_idx])

        # ── 데이터 플래그는 **맨 마지막**이다. perm·scale·base_action 이 모두 16 레이아웃을
        # 가정하므로 17번째 칸은 그 뒤에 붙어야 한다.
        flags = self.flags[ds_idx]
        if flags.get("pad_hold") and f"{ACTION_KEY}_is_pad" in item:
            # 키는 남긴다 -- 손실(modeling_act.py:143)과 VAE 마스크(:427)가 키로 색인한다.
            # 값은 lerobot 이 이미 마지막 action 으로 클램프해 뒀으므로(lerobot_dataset.py:916)
            # 마스크만 풀면 「머물러라」 가 감독된다.
            item[f"{ACTION_KEY}_is_pad"] = torch.zeros_like(item[f"{ACTION_KEY}_is_pad"])
        if flags.get("progress") and ACTION_KEY in item:
            span = self.bounds[ds_idx][int(item["episode_index"])]
            act = item[ACTION_KEY]
            k = act.shape[0] if act.ndim > 1 else 1
            p = progress_values(int(item["index"]), k, span, self.progress_starts[ds_idx])
            col = torch.as_tensor(p, dtype=act.dtype)
            item[ACTION_KEY] = (torch.cat([act, col.unsqueeze(-1)], dim=-1) if act.ndim > 1
                                else torch.cat([act, col[:1]], dim=-1))

        # ── 2라운드 ENV 단계 토큰은 **맨 마지막**이다 (§94.7). state 뒤 원핫 K 칸과 **같은**
        # 벡터를 ``observation.environment_state`` 로 한 번 더 준다 -- state 쪽은 건드리지
        # 않으므로 27D 는 그대로고, ACT 인코더에만 토큰이 하나 늘어난다.
        if self.env_stage_token and STATE_KEY in item:
            apply_env_stage_token(item, int(self.onehots[ds_idx][0]),
                                  int(self.onehots[ds_idx][1]))

        # ── 4라운드 후보 경계 충돌 샘플 (§94.15). 원핫·ENV·progress 가 다 붙은 **뒤**에
        # 덮어쓴다 -- 이 샘플은 「같은 장면, 직전 단계의 원핫, 머물기 action」 이다.
        # hold 여부는 받은 프레임의 전역 index 로 정한다 (요청한 위치가 아니라):
        # ``_get_with_retry`` 가 디코드 실패 때 다른 위치를 돌려줄 수 있다.
        hold_rows = self.hold_rows[ds_idx]
        is_hold = hold_rows is not None and int(item["index"]) in hold_rows
        if is_hold:
            k = int(self.onehots[ds_idx][1])
            prev = int(self.hold_prev[ds_idx])
            # state 뒤 K 칸을 직전 단계로 다시 쓴다 (앞의 16칸·영상은 그대로).
            item[STATE_KEY] = apply_task_onehot(item[STATE_KEY][..., :-k], (prev, k))
            if self.env_stage_token:
                apply_env_stage_token(item, prev, k)
            if ACTION_KEY in item:
                # 「머물기」 = 이 프레임의 action 행(정지 중 기록된 명령)을 청크 전체에 복제.
                # state 의 팔 14칸을 복제하지 않는 이유는 모듈 docstring 참조 (그리퍼 영점).
                act = item[ACTION_KEY]
                row = act[:1] if act.ndim > 1 else act.unsqueeze(0)
                n = act.shape[0] if act.ndim > 1 else 1
                held = row.repeat(n, *([1] * (row.ndim - 1)))
                held[..., BASE] = 0.0                      # 정지 구간에도 남아 있는 베이스 명령을 끈다
                if held.shape[-1] > 16:
                    held[..., 16] = 1.0                    # 진행도: 이 단계는 이미 끝났다
                item[ACTION_KEY] = held if act.ndim > 1 else held[0]
            if f"{ACTION_KEY}_is_pad" in item:
                item[f"{ACTION_KEY}_is_pad"] = torch.zeros_like(item[f"{ACTION_KEY}_is_pad"])

        # ── 5라운드 후보 기하 증강 (§94.30, 실기 t01·t02 의 「시작 장면이 멀다/어긋났다」).
        # 드롭아웃 **앞**: 가려질 영상을 미리 비틀어도 결과는 0 이라 순서는 뜻이 없지만, 살아남는
        # 영상에는 증강이 걸려 있어야 한다. 난수는 torch 전역(DataLoader 가 워커마다 다른 시드를
        # 준다) -- ``_rng`` 와 섞지 않아 드롭아웃 열을 그대로 둔다. 채움값은 그 영상의 채널 평균
        # (검은 테두리가 「멀다」 의 지름길 단서가 되지 않게).
        affine = getattr(self, "image_affine", None)
        if affine and not is_hold:
            # hold 샘플은 건너뛴다(드롭아웃과 같이 — 「같은 영상, 다른 원핫」 이 그 샘플의 전부, codex 10/08).
            # 난수: DataLoader 워커 시드는 rank 사이에 같을 수 있어(같은 --seed) 전역 RNG 만 쓰면 2-GPU 증강이
            # rank 간에 복제된다(codex 10/08) → 받은 프레임의 전역 index 와 워커 안 호출 수를 섞은 생성기를 쓴다.
            # rank 들은 서로 다른 index 를 뽑으므로 열이 갈린다.
            self._aff_ctr = getattr(self, "_aff_ctr", 0) + 1
            g = torch.Generator().manual_seed(
                (torch.initial_seed() * 1000003 + int(item["index"]) * 7919 + self._aff_ctr) % (2**63 - 1))
            # spec 순서 → 키 순서로 같은 생성기에서 뽑는다 -- spec 1개(옛 dict 플래그)면 난수 소비가 예전과 바이트 동일.
            for spec in affine:
                for key in spec["keys"]:
                    if key in item and torch.rand((), generator=g) < spec["p"]:
                        item[key] = _random_affine(item[key], spec, g)

        # ── 3라운드 후보 영상 모달리티 드롭아웃은 **가장 마지막**이다 (§94.10). 리사이즈·
        # perm·scale 이 끝난 뒤 가려야 「0 으로 가렸다」 가 모델이 보는 텐서에 그대로 남는다.
        # dtype·shape 는 ``zeros_like`` 로 유지한다. **정규화 통계는 손대지 않는다** --
        # 검은 영상이 정규화되면 음수 상수가 되고, 그것이 의도다.
        # 동전은 키 존재 여부와 무관하게 항상 뽑는다 (난수열을 결정적으로 두려고).
        # ``boundary_hold`` 샘플에는 **적용하지 않는다** (§94.15) -- 「영상이 같은데 원핫이
        # 다르다」 가 그 샘플의 전부이므로 영상이 가려지면 쌍이 성립하지 않는다. 동전은 그래도
        # 뽑아 난수열의 길이를 샘플마다 같게 둔다.
        if self._drop_all is not None:
            if self._rng.random() < self._drop_all and not is_hold:
                for key in self.image_keys:
                    if key in item:
                        item[key] = torch.zeros_like(item[key])
        else:
            for key, p in self._drop_keys:
                if self._rng.random() < p and not is_hold and key in item:
                    item[key] = torch.zeros_like(item[key])
        # ── state 입력 제거는 **가장 마지막** (ENV 토큰·boundary_hold 재라벨이 state 를 읽은 뒤). 키를 지우지 않고
        # (1,) 0 자리표시로 -- ACT 0.4.1 이 ``batch[OBS_STATE].device`` 만 읽는다 (모듈 docstring ``state_free``).
        if self.state_free and STATE_KEY in item:
            st = item[STATE_KEY]
            item[STATE_KEY] = torch.zeros(*st.shape[:-1], 1, dtype=st.dtype)
        return item

    def _get_with_retry(self, ds_idx: int, local: int, attempts: int = 12):
        """Fetch one frame, retrying elsewhere if the video decoder refuses it.

        Attempt order: the frame itself, then it again, then two neighbours, then random
        positions. Adjacent frames usually live in the same video file, so retrying only
        those repeats the same failure -- the jump is what actually recovers.
        """
        index_map = self.index_maps[ds_idx]
        n = self.lengths[ds_idx]
        first_error = None
        for attempt in range(attempts):
            if attempt == 0 or attempt == 1:
                pos = local
            elif attempt <= 3:
                pos = (local + attempt - 1) % n
            else:
                pos = self._rng.randrange(n)
            real = int(index_map[pos]) if index_map is not None else pos
            try:
                return self.datasets[ds_idx][real]
            except Exception as exc:  # torchcodec raises bare RuntimeError
                if first_error is None:
                    first_error = exc
                self.skipped[ds_idx] += 1
        raise RuntimeError(
            f"{self.datasets[ds_idx].repo_id}: {attempts} attempts around frame {local}"
            f" failed to decode ({type(first_error).__name__}: {first_error})"
        ) from first_error

    def skip_report(self) -> str:
        total = int(sum(self.skipped))
        if not total:
            return "no frames were skipped for decode errors"
        worst = sorted(
            ((n, self.datasets[i].repo_id) for i, n in enumerate(self.skipped) if n),
            reverse=True,
        )
        detail = ", ".join(f"{repo}={n}" for n, repo in worst[:8])
        return f"skipped {total} undecodable frames ({detail})"

    def sample_weights(self, weights: list[float]) -> torch.Tensor:
        """Per-frame weights that give each dataset its requested share of samples."""
        total = sum(weights)
        per_frame = [
            (w / total) / max(n, 1) for w, n in zip(weights, self.lengths, strict=True)
        ]
        return torch.tensor(
            np.repeat(per_frame, self.lengths), dtype=torch.double
        )


def load_manifest(path: str) -> list[dict]:
    entries = json.loads(Path(path).read_text())
    if not isinstance(entries, list) or not entries:
        raise SystemExit(f"{path}: expected a non-empty JSON list")
    return entries


def _check_image_dropout(entries: list[dict], video_keys: list[str] | None = None) -> dict | None:
    """``image_dropout`` 을 검사해 돌려준다 (§94.10). 없으면 ``None``.

    오타가 조용히 무효가 되는 것이 이 플래그의 가장 큰 위험이다 -- 「영상을 가려 원핫을
    쓰게 만든다」 가 안 걸린 채 2라운드와 같은 런이 120K 돌면 하루를 버린다. 그래서 모르는
    키·범위 밖 p·``all`` 과 다른 키의 혼용·항목별 불일치를 **전부 거부한다**.

    ``video_keys`` 가 ``None`` 이면 키 이름 검사만 건너뛴다 -- 데이터셋 12개를 로드하기
    **전에** 나머지 검사를 돌려 빨리 죽이려고 ``build_dataset`` 이 두 번 부른다.
    """
    drops = [e.get("image_dropout") for e in entries]
    if all(d is None for d in drops):
        return None
    odd = [entries[i].get("repo_id", i) for i, d in enumerate(drops) if d != drops[0]]
    if odd:
        raise SystemExit(
            f"image_dropout 은 모든 항목에 같은 값으로 있어야 한다 (다른 항목: {odd})")
    spec = drops[0]
    if not isinstance(spec, dict) or not spec:
        raise SystemExit(
            f"image_dropout 은 비어 있지 않은 {{'<image key>': p}} 또는 {{'all': p}} dict 여야 "
            f"한다 (받은 값 {spec!r})")
    if IMAGE_DROPOUT_ALL in spec and len(spec) > 1:
        raise SystemExit(
            f"image_dropout 의 {IMAGE_DROPOUT_ALL!r} 은 다른 키와 함께 쓸 수 없다 -- 한 번의 "
            f"동전으로 세 카메라를 같이 가리는 모드다 (받은 키 {sorted(spec)})")
    for k, v in spec.items():
        if video_keys is not None and k != IMAGE_DROPOUT_ALL and k not in video_keys:
            raise SystemExit(f"image_dropout 키 {k!r} 는 영상 키가 아니다. 가능한 키: "
                             f"{[IMAGE_DROPOUT_ALL] + list(video_keys)}")
        if isinstance(v, bool) or not isinstance(v, (int, float)):
            raise SystemExit(f"image_dropout[{k!r}] = {v!r}: 0 ≤ p ≤ 1 인 숫자여야 한다")
        if not 0.0 <= float(v) <= 1.0:
            raise SystemExit(f"image_dropout[{k!r}] = {v!r}: 0 ≤ p ≤ 1 이어야 한다")
    return dict(spec)


def _check_state_dropout(entries: list[dict]) -> dict | None:
    """``state_dropout`` 을 검사해 돌려준다 (§94.62). 없으면 ``None``.

    ``image_dropout`` 과 같은 이유로 오타·누락을 **전부 거부한다**: 모르는 키·``p``·``dims`` 누락·
    범위 밖 p·모르는 dims·항목별 불일치. 데이터셋을 로드하기 전에 부를 수 있다 (영상 키가 필요 없다).
    """
    raw = [e.get("state_dropout") for e in entries]
    if all(v is None for v in raw):
        return None
    odd = [entries[i].get("repo_id", i) for i, v in enumerate(raw) if v != raw[0]]
    if odd:
        raise SystemExit(
            f"state_dropout 은 모든 항목에 같은 값으로 있어야 한다 (다른 항목: {odd})")
    spec = raw[0]
    if not isinstance(spec, dict) or set(spec) != {"p", "dims"}:
        raise SystemExit(
            f"state_dropout 은 정확히 {{'p': <0~1>, 'dims': 'arm'}} 두 키의 dict 여야 한다 "
            f"(받은 값 {spec!r})")
    p, dims = spec["p"], spec["dims"]
    if isinstance(p, bool) or not isinstance(p, (int, float)) or not 0.0 <= float(p) <= 1.0:
        raise SystemExit(f"state_dropout['p'] = {p!r}: 0 ≤ p ≤ 1 인 숫자여야 한다")
    if not isinstance(dims, str) or dims not in STATE_DROPOUT_DIMS:
        raise SystemExit(f"state_dropout['dims'] = {dims!r}: 가능한 값 {sorted(STATE_DROPOUT_DIMS)}")
    return dict(spec)


def _check_action_space(entries: list[dict]) -> tuple[str, bool]:
    """``action_space``·``state_free`` 를 검사해 ``(action_space, state_free)`` 로 돌려준다 (없으면 ``("joint", False)``).

    ``env_stage_token`` 과 같은 규칙으로 **항목 전부 같은 값** (빠진 항목은 기본값으로 센다). 데이터셋을 로드하기
    전에 끝나는 검사라 ``build_dataset`` 맨 앞에서 부른다. 깨지는 조합은 모듈 docstring ``action_space`` 참조.
    """
    spaces = [e.get("action_space", "joint") for e in entries]
    frees = [e.get("state_free", False) for e in entries]
    if all(s == "joint" for s in spaces) and all(v is False for v in frees):
        return "joint", False
    bad = [s for s in spaces if s not in ACTION_SPACES]
    if bad:
        raise SystemExit(f"action_space = {bad[0]!r}: 가능한 값 {list(ACTION_SPACES)}")
    bad = [v for v in frees if not isinstance(v, bool)]
    if bad:
        raise SystemExit(f"state_free = {bad[0]!r}: true/false 여야 한다")
    for name, vals in (("action_space", spaces), ("state_free", frees)):
        odd = [entries[i].get("repo_id", i) for i, v in enumerate(vals) if v != vals[0]]
        if odd:
            raise SystemExit(f"{name} 은 모든 항목에 같은 값으로 있어야 한다 (다른 항목: {odd})")
    space, free = spaces[0], frees[0]

    def _any(key):
        return [e.get("repo_id", i) for i, e in enumerate(entries) if e.get(key)]

    if space == "rel_eef":
        for key, why in (("state_dropout", "참조 자세 q0 = state 팔 칸이 오염된다"),
                         ("progress", "action 17번째 칸과 같이 검증하지 않았다"),
                         ("boundary_hold", "hold 샘플의 머물기 action 복제는 절대 관절을 가정한다")):
            if _any(key):
                raise SystemExit(f"action_space=rel_eef 는 {key} 와 같이 못 쓴다 -- {why} ({_any(key)[:3]})")
        for key in ("action_perm", "state_perm", "state_select", "layout", "scale"):
            if any(e.get(key) is not None for e in entries):
                raise SystemExit(f"action_space=rel_eef 는 {key!r} 와 같이 못 쓴다 -- 통계 패스가 원 parquet 열"
                                 f"(팔 0:6·7:13, 라디안)을 읽으므로 열 변환이 있으면 통계가 샘플과 어긋난다")
    if free:
        if any(e.get("task_onehot") for e in entries) and not all(e.get("env_stage_token") for e in entries):
            raise SystemExit("state_free 는 task_onehot 이 있으면 env_stage_token 이 필요하다 -- 원핫이 state 꼬리에만 "
                             "있으므로 state 를 빼면 단계 정보가 사라진다")
        for key in ("state_dropout", "mask_state_dims"):
            if _any(key):
                raise SystemExit(f"state_free 는 {key} 와 같이 못 쓴다 -- state 통계가 없다 ({_any(key)[:3]})")
    return space, free


def _check_action_space_resume(cfg, space: str, free: bool) -> None:
    """``--policy.path``/``--resume`` 체크포인트의 사본 매니페스트와 ``(action_space, state_free)`` 가 같은지 본다.

    ``lerobot_train.py:219-237`` 이 그 경로에서 매니페스트 쪽 통계로 덮어쓰므로 다르면 action 의 뜻이 조용히
    바뀐다 (``_check_state_mask_resume`` 과 같은 이유). 같으면 아무것도 찍지 않는다 (플래그 없는 기존 경로 불변).
    """
    pre = getattr(getattr(cfg, "policy", None), "pretrained_path", None)
    if not pre:
        return
    path = Path(str(pre))
    got = trained_action_space(path) if path.is_dir() else (None, None)
    if got[0] is None:
        if space != "joint" or free:
            logging.warning(f"pretrained_path {pre} 에서 사본 매니페스트를 못 찾아 action_space/state_free 를 "
                            f"대조하지 못했다 (매니페스트 {space}/{free})")
        return
    if got != (space, free):
        msg = (f"resume/warm start: 체크포인트 {path} 는 action_space={got[0]} state_free={got[1]} 인데 매니페스트는 "
               f"{space}/{free} -- lerobot_train 이 매니페스트 쪽 통계로 덮어써 action 의 뜻이 조용히 바뀐다")
        if os.environ.get("ALLOW_ACTION_SPACE_CHANGE") != "1":
            raise SystemExit(msg + ". 의도한 warm start 면 ALLOW_ACTION_SPACE_CHANGE=1")
        logging.warning(msg + " (ALLOW_ACTION_SPACE_CHANGE=1 로 허용)")


def _share_counts(stats: dict, count: float) -> dict:
    """모든 키의 ``count`` 를 ``count`` 로 바꾼다 (§94.48 ``stats_by_weight``).

    ``aggregate_feature_stats`` 는 mean·분산·분위값을 ``count`` 로 가중해 합친다. 그래서 count 만
    바꾸면 합친 통계가 「프레임 수 비례」 에서 「샘플링 몫 비례」 로 바뀐다 -- 모델이 실제로 보는
    분포와 같은 가중이다. 영상 키도 바꾼다(ACT 는 VISUAL 도 MEAN_STD).
    """
    out = copy.deepcopy(stats)
    for feature in out.values():
        if "count" in feature:
            feature["count"] = np.array([float(count)], dtype=np.float64)
    return out


def _check_stats_by_weight(entries: list[dict]) -> list[float] | None:
    """``stats_by_weight`` 를 검사해 항목별 샘플링 몫 ``w_i/Σw`` 를 돌려준다. 없으면 ``None``.

    모든 항목에 ``true`` 로 있어야 한다 -- 일부만 켜는 것은 뜻이 없고 오타는 조용히 무효가 된다.
    몫이 ``w_i/Σw`` 인 것은 ``main()`` 의 ``use_weights`` 가 참일 때(가중치가 다르거나
    ``balance``)뿐이다. 거짓이면 샘플러가 프레임 비례로 뽑아 지금 통계가 이미 샘플 분포와 같으므로,
    켜면 오히려 어긋난다 -- 그래서 거부한다. 판정식은 ``main()`` 과 같아야 한다.
    """
    raw = [e.get("stats_by_weight") for e in entries]
    if all(v is None for v in raw):
        return None
    odd = [entries[i].get("repo_id", i) for i, v in enumerate(raw) if v is not True]
    if odd:
        raise SystemExit(f"stats_by_weight 는 모든 항목에 true 로 있어야 한다 (다른 항목: {odd})")
    # trim_idle·boundary_hold 는 샘플러가 보는 프레임(index_maps·hold 꼬리)을 바꾸지만 통계는
    # _subset_stats 로 선택 에피소드 **전체**를 본다 -- 몫만 맞추고 분포는 어긋난다 (codex 10/12).
    combo = [e.get("repo_id", i) for i, e in enumerate(entries)
             if e.get("trim_idle") or e.get("boundary_hold")]
    if combo:
        raise SystemExit(f"stats_by_weight 는 trim_idle·boundary_hold 와 같이 못 쓴다 "
                         f"(통계가 샘플 프레임 집합과 달라진다): {combo[:3]}")
    weights = [float(e.get("weight", 1.0)) for e in entries]
    if any(not math.isfinite(w) or w <= 0 for w in weights):
        raise SystemExit(f"stats_by_weight: weight 는 모두 유한한 양수여야 한다 ({weights})")
    use_weights = (any(w != weights[0] for w in weights)
                   or any(e.get("balance") for e in entries))
    if not use_weights:
        raise SystemExit("stats_by_weight 는 가중 샘플링(가중치가 다르거나 balance)일 때만 뜻이 있다 "
                         "-- 지금은 프레임 비례 샘플이라 기존 통계가 이미 샘플 분포와 같다")
    total = sum(weights)
    return [w / total for w in weights]


def _check_boundary_hold(entries: list[dict]) -> list[float] | None:
    """``boundary_hold`` 를 검사해 항목별 비율 리스트로 돌려준다 (§94.15). 없으면 ``None``.

    ``image_dropout`` 과 같은 이유로 **오타·누락을 전부 거부한다**: 플래그가 조용히 무효가 된
    채 120K 가 돌면 하루를 버린다. 한 항목에라도 키가 있으면 **12항목 전부에 키가 있어야**
    하고(값 0/false 허용), 0 이 아닌 값은 **하나뿐**이어야 한다. 데이터셋을 로드하기 전에
    끝나는 검사라 ``build_dataset`` 맨 앞에서 한 번만 부른다.

    ``trim_idle`` 이 필요한 이유: 이 플래그가 되살리는 프레임이 트림이 버리는 프레임이다.
    트림이 꺼져 있으면 같은 프레임이 **원래 라벨로도** 풀에 있어 「같은 장면, 다른 원핫」 이
    아니라 **같은 장면에 두 라벨**이 되고, 모델은 평균으로 흡수한다 (§94.6 과 같은 실패).
    ``task_onehot`` 이 필요한 이유: 재라벨할 원핫이 없으면 할 일이 없다.
    ``base_action`` 이 ``vel`` 이어야 하는 이유: 베이스 2칸 0 이 「정지」 인 것은 속도 레이아웃
    에서만이고, ``odom`` 에서는 「원점으로 가라」 가 된다.
    """
    raw = [e.get("boundary_hold") for e in entries]
    if all(v is None for v in raw):
        return None
    missing = [entries[i].get("repo_id", i) for i, v in enumerate(raw) if v is None]
    if missing:
        raise SystemExit(
            f"boundary_hold 는 **모든 항목에** 있어야 한다 (끄는 항목은 0 또는 false 로 명시). "
            f"빠진 항목: {missing}")
    fracs = []
    for e, v in zip(entries, raw, strict=True):
        if v is False:
            v = 0.0
        if v is True or not isinstance(v, (int, float)):
            raise SystemExit(f"{e['repo_id']}: boundary_hold = {v!r} -- 0 ≤ f ≤ 1 인 숫자 "
                             f"(또는 false) 여야 한다")
        v = float(v)
        if not 0.0 <= v <= 1.0:
            raise SystemExit(f"{e['repo_id']}: boundary_hold = {v} -- 0 ≤ f ≤ 1 이어야 한다")
        fracs.append(v)
    nonzero = sorted({v for v in fracs if v > 0})
    if not nonzero:
        raise SystemExit("boundary_hold 가 전 항목 0 이다 -- 끄려면 키를 **전부 빼라** "
                         "(0 만 남기면 플래그를 줬다고 착각한 채 아무 일도 안 일어난다)")
    if len(nonzero) > 1:
        raise SystemExit(f"boundary_hold 의 0 이 아닌 값은 하나여야 한다 (받은 값 {nonzero}) -- "
                         f"항목별로 다른 비율은 데이터셋마다 몫이 달라지는 것과 구별되지 않는다")
    bad_trim = [e["repo_id"] for e, v in zip(entries, fracs, strict=True)
                if v > 0 and not e.get("trim_idle")]
    if bad_trim:
        raise SystemExit(f"boundary_hold 는 trim_idle 이 있어야 한다 -- 되살리는 프레임이 트림이 "
                         f"버리는 프레임이다 (빠진 항목: {bad_trim})")
    bad_hot = [e["repo_id"] for e, v in zip(entries, fracs, strict=True)
               if v > 0 and not e.get("task_onehot")]
    if bad_hot:
        raise SystemExit(f"boundary_hold 는 task_onehot 이 있어야 한다 -- 직전 단계로 재라벨할 "
                         f"원핫이 없다 (빠진 항목: {bad_hot})")
    bad_base = [e["repo_id"] for e, v in zip(entries, fracs, strict=True)
                if v > 0 and e.get("base_action", "vel") != "vel"]
    if bad_base:
        raise SystemExit(f"boundary_hold 는 base_action='vel' 이어야 한다 -- 베이스 2칸 0 이 "
                         f"「정지」 인 것은 속도 레이아웃에서만이다 (어긋난 항목: {bad_base})")
    return fracs


# ── 5라운드 후보: state 칸 마스크 (§94.21·§94.22). 2호기 D2: 모델이 그리퍼를 영상이 아니라 **지금 state
# 그리퍼**를 따라 내서(교환 재현율 ≈1, 상관 0.45~0.99) 폐루프에선 영영 안 연다. 학습 때만 가리면 배포의
# 「state 가 있는」 경로가 여전히 복사하므로, 마스크는 **학습·채점·배포에서 같아야** 한다. 가장 싼 길:
# 그 칸의 정규화 std 를 아주 크게 두면 (x − mean)/std ≈ 0 이 되어 칸이 사실상 상수가 되고, 통계는 체크포인트의
# 전처리기 safetensors 에 실려 가므로 채점 도구의 ``pre()`` 와 로봇 PC 가 **코드 변경 없이** 같은 마스크를 받는다
# (lerobot 0.4.1·0.4.4 모두 STATE=MEAN_STD, 분모 std + 1e-8, 클램프 없음; 로봇 PC 의 record 는 ACT 에서 체크포인트
# 통계를 그대로 쓴다 -- 원핫 27D state 가 같은 길로 돌고 있다). 1e8 이면 그리퍼 0~0.04 가 ±4e-10 이 된다.
STATE_MASK_STD = 1e8


def _random_affine(img: torch.Tensor, cfg: dict, g: torch.Generator | None = None) -> torch.Tensor:
    """(C,H,W) float 영상 하나에 무작위 기하 변환: 회전 ±degrees, 이동 ±translate(비율), 배율 scale[0]~[1].

    배율 < 1 은 「더 멀리서 본 장면」(장면이 작아지고 가장자리가 비는 것), > 1 은 「더 가까이」.
    비는 가장자리는 그 영상의 채널 평균으로 채운다. 학습 전용 -- 채점·배포 경로에는 없다.
    """
    from torchvision.transforms.v2 import functional as TF

    from torchvision.transforms import InterpolationMode

    h, w = img.shape[-2:]
    r = lambda: torch.rand((), generator=g)  # noqa: E731
    ang = float((r() * 2 - 1) * cfg["degrees"])
    tx = int(round(float((r() * 2 - 1) * cfg["translate"][0] * w)))
    ty = int(round(float((r() * 2 - 1) * cfg["translate"][1] * h)))
    lo, hi = cfg["scale"]
    sc = float(lo + r() * (hi - lo))
    fill = [float(v) for v in img.reshape(img.shape[0], -1).mean(1)]
    # BILINEAR: 기본 NEAREST 는 회전·축소 영상에 계단 무늬라는 별도 단서를 남긴다(codex 10/08).
    return TF.affine(img, angle=ang, translate=[tx, ty], scale=sc, shear=[0.0, 0.0],
                     interpolation=InterpolationMode.BILINEAR, fill=fill)


_AFFINE_FIELDS = ("keys", "p", "degrees", "translate", "scale")


def _check_image_affine(entries: list[dict], video_keys: list[str] | None = None) -> list[dict] | None:
    """``image_affine`` 을 검사해 정규화한 **spec 리스트**로 돌려준다 (없으면 None). 다른 플래그처럼 모든 항목에 같은 값.

    형식: spec 하나 ``{"keys": [영상 키…] 또는 "all", "p": 0~1, "degrees": ≥0, "translate": [tx, ty] (0~0.5),
    "scale": [lo, hi] (0.3~2, lo ≤ hi)}`` 또는 그 리스트 (카메라마다 다른 범위, R3). dict 하나는 spec 1개짜리 리스트와 같다.
    모르는 필드·spec 사이에 겹친 카메라 키는 거부한다. ``"all"`` 은 spec 이 하나일 때만.
    """
    raw = [e.get("image_affine") for e in entries]
    if all(v is None for v in raw):
        return None
    if any(v != raw[0] for v in raw):
        raise SystemExit("image_affine 은 모든 항목에 같은 값으로 있어야 한다")
    specs_raw = raw[0] if isinstance(raw[0], list) else [raw[0]]
    if not specs_raw or not all(isinstance(c, dict) for c in specs_raw):
        raise SystemExit(f"image_affine = {raw[0]!r} -- dict 하나 또는 dict 의 비지 않은 리스트여야 한다")
    specs, seen = [], []
    for c in specs_raw:
        unknown = sorted(set(c) - set(_AFFINE_FIELDS))
        if unknown:
            raise SystemExit(f"image_affine spec {c!r} 의 모르는 필드 {unknown} (가능: {list(_AFFINE_FIELDS)})")
        try:
            p = float(c["p"]); deg = float(c.get("degrees", 0.0))
            tr = [float(x) for x in c.get("translate", [0.0, 0.0])]; sc = [float(x) for x in c.get("scale", [1.0, 1.0])]
        except (KeyError, TypeError, ValueError) as err:
            raise SystemExit(f"image_affine = {c!r} 을 읽지 못했다: {err}")
        if not (0 <= p <= 1 and 0 <= deg < 180 and len(tr) == 2 and all(0 <= x <= 0.5 for x in tr)
                and len(sc) == 2 and 0.3 <= sc[0] <= sc[1] <= 2.0):
            raise SystemExit(f"image_affine = {c!r} -- p∈[0,1], degrees≥0, translate∈[0,0.5]², 0.3≤scale lo≤hi≤2 여야 한다")
        keys = c.get("keys", "all")
        if keys == "all" and len(specs_raw) > 1:
            raise SystemExit(f"image_affine keys \"all\" 은 spec 이 하나일 때만 쓸 수 있다 ({len(specs_raw)}개)")
        if video_keys is not None:
            if keys != "all" and (not isinstance(keys, list) or not keys or not all(isinstance(k, str) for k in keys)):
                raise SystemExit(f"image_affine keys 는 문자열 리스트(비지 않음) 또는 \"all\" 이어야 한다: {keys!r}")
            keys = list(video_keys) if keys == "all" else list(keys)
            bad = [k for k in keys if k not in video_keys]
            if bad:
                raise SystemExit(f"image_affine keys {bad} 는 영상 키가 아니다 (가능: {video_keys})")
        if keys != "all":
            dup = [k for k in keys if k in seen or list(keys).count(k) > 1]
            if dup:
                raise SystemExit(f"image_affine keys {sorted(set(dup))} 가 두 번 이상 나온다 (spec 사이 겹침 금지)")
            seen += list(keys)
        specs.append({"keys": keys, "p": p, "degrees": deg, "translate": tr, "scale": sc})
    return specs


def _check_state_mask(entries: list[dict]) -> list[int] | None:
    """``mask_state_dims`` 를 검사해 정렬된 칸 목록으로 돌려준다 (없으면 ``None``).

    ``image_dropout``·``boundary_hold`` 와 같은 이유로 오타·누락을 전부 거부한다: 한 항목에라도 있으면
    **모든 항목에 같은 값**이어야 한다(통계는 모든 데이터셋을 합친 뒤 한 번 고치므로 항목별 값은 뜻이 없다).
    칸은 16D 레이아웃 ``[left7, right7, x.vel, theta.vel]`` 의 0~15 -- 원핫 칸(16~)은 가릴 수 없다.
    """
    raw = [e.get("mask_state_dims") for e in entries]
    if all(v is None for v in raw):
        return None
    missing = [entries[i].get("repo_id", i) for i, v in enumerate(raw) if v is None]
    if missing:
        raise SystemExit(f"mask_state_dims 는 **모든 항목에** 같은 값으로 있어야 한다 (빠진 항목: {missing})")
    first = raw[0]
    odd = [entries[i]["repo_id"] for i, v in enumerate(raw) if v != first]
    if odd:
        raise SystemExit(f"mask_state_dims 는 모든 항목에 같은 값이어야 한다 (다른 항목: {odd})")
    if (not isinstance(first, list) or not first
            or not all(isinstance(d, int) and not isinstance(d, bool) for d in first)):
        raise SystemExit(f"mask_state_dims = {first!r} -- 정수 칸 번호의 비지 않은 리스트여야 한다 (예: [6, 13])")
    dims = sorted(set(first))
    if len(dims) != len(first) or dims[0] < 0 or dims[-1] > 15:
        raise SystemExit(f"mask_state_dims = {first!r} -- 0~15 의 서로 다른 칸이어야 한다 "
                         f"(16D state; 원핫 칸 16~ 은 가릴 수 없다)")
    return dims


def _check_state_mask_resume(cfg, state_mask: list[int] | None) -> None:
    """``--resume``·``--policy.path`` warm start 에서 체크포인트의 마스크와 매니페스트 마스크가 같은지 본다.

    ``lerobot_train.py:219-237`` 은 pretrained_path 경로에서 **매니페스트 쪽 통계로 체크포인트 통계를 덮어쓴다** —
    마스크 없는 매니페스트로 이어 돌리면 마스크가 조용히 사라지고, 반대도 조용히 생긴다(codex 10/08). 그래서
    체크포인트 normalizer 의 std ≥ 1e7 칸과 ``mask_state_dims`` 가 다르면 거부한다. 의도한 warm start 면
    ``ALLOW_STATE_MASK_CHANGE=1``. pretrained_path 가 로컬 폴더가 아니면(허브 id) 대조하지 못했다고 경고만 한다.
    """
    pre = getattr(getattr(cfg, "policy", None), "pretrained_path", None)
    if not pre:
        return
    path = Path(str(pre))
    files = sorted(path.glob("policy_preprocessor_step_*_normalizer_processor.safetensors")) if path.is_dir() else []
    if not files:
        logging.warning(f"pretrained_path {pre} 에서 normalizer 통계를 못 찾아 체크포인트 마스크를 대조하지 못했다 "
                        f"(매니페스트 mask_state_dims={state_mask}) -- 매니페스트 쪽 통계가 이긴다")
        return
    from safetensors.torch import load_file

    std = load_file(str(files[0])).get(f"{STATE_KEY}.std")
    got = [] if std is None else [i for i, v in enumerate(std.tolist()[:16]) if v >= 1e7]
    want = list(state_mask or [])
    if got != want:
        msg = (f"resume/warm start: 체크포인트 {path} 의 마스크 칸 {got} ≠ 매니페스트 mask_state_dims {want} -- "
               f"lerobot_train 은 이 경로에서 매니페스트 쪽 통계로 체크포인트 통계를 덮어쓰므로 마스크가 조용히 바뀐다")
        if os.environ.get("ALLOW_STATE_MASK_CHANGE") != "1":
            raise SystemExit(msg + ". 의도한 warm start 면 ALLOW_STATE_MASK_CHANGE=1")
        logging.warning(msg + " (ALLOW_STATE_MASK_CHANGE=1 로 허용)")
    else:
        logging.info(f"  resume/warm start 마스크 대조: 체크포인트 {got} == 매니페스트 {want}")


def _apply_state_mask(meta, dims: list[int]) -> None:
    """``meta.stats[observation.state]["std"]`` 의 ``dims`` 칸을 ``STATE_MASK_STD`` 로 (평균 그대로)."""
    feature = meta.stats[STATE_KEY]
    std = np.asarray(feature["std"], dtype=np.float64).copy()
    std[dims] = STATE_MASK_STD
    feature["std"] = std


def build_dataset(cfg, entries: list[dict]) -> ConcatLeRobotDataset:
    # 데이터셋 12개를 로드하기 **전에** 거부할 수 있는 것은 먼저 거부한다 (영상 키 이름만 뒤로).
    _check_image_dropout(entries)
    state_dropout = _check_state_dropout(entries)
    if state_dropout is not None:
        # 채움 = 집계 mean 이 「정규화 후 0」 인 것은 MEAN_STD 에서만 참이다 (mask_state_dims 와 같은 검사).
        nm = getattr(getattr(cfg, "policy", None), "normalization_mapping", None) or {}
        mode = nm.get("STATE")
        if mode is None or str(getattr(mode, "value", mode)) != "MEAN_STD":
            raise SystemExit(f"state_dropout 은 policy.normalization_mapping['STATE'] == MEAN_STD 에서만 "
                             f"「정규화 후 0」 이 된다 (지금 {mode!r})")
    boundary_hold = _check_boundary_hold(entries)
    stat_shares = _check_stats_by_weight(entries)
    state_mask = _check_state_mask(entries)
    if state_mask is not None:
        # 마스크는 MEAN_STD 의 std 만 고친다 -- MIN_MAX·QUANTILE* 은 std 를 안 보고 IDENTITY 는 통과시키므로
        # 그 모드면 「학습·채점·배포 공통 마스크」 로그만 찍히고 조용히 무효가 된다 (리뷰 10/07, normalize_processor.py:339~).
        nm = getattr(getattr(cfg, "policy", None), "normalization_mapping", None) or {}
        mode = nm.get("STATE")
        if mode is None or str(getattr(mode, "value", mode)) != "MEAN_STD":
            raise SystemExit(f"mask_state_dims 는 policy.normalization_mapping['STATE'] == MEAN_STD 에서만 걸린다 "
                             f"(지금 {mode!r}) -- std 트릭이 무효가 된다")
    # 마스크가 없는 매니페스트라도 마스크된 체크포인트에서 이어 돌리면 마스크가 사라지므로 항상 대조한다.
    _check_state_mask_resume(cfg, state_mask)
    action_space, state_free = _check_action_space(entries)
    if state_free:
        ptype = str(getattr(getattr(cfg, "policy", None), "type", "") or "")
        if ptype != "act":
            raise SystemExit(f"state_free 는 ACT 에서만 확인했다 (policy.type={ptype!r}) -- 자리표시 state 를 다른 "
                             f"정책이 어떻게 읽는지 모른다")
    # 플래그가 없어도 대조한다 (rel_eef 체크포인트에서 관절 매니페스트로 이어 돌리는 경우). 같으면 조용하다.
    _check_action_space_resume(cfg, action_space, state_free)
    image_transforms = (
        ImageTransforms(cfg.dataset.image_transforms) if cfg.dataset.image_transforms.enable else None
    )
    datasets, perms, episode_sets, scales, tasks, base_modes = [], [], [], [], [], []
    action_modes: list[str] = []
    delta_timestamps = None
    for entry in entries:
        repo_id = entry["repo_id"]
        mode = entry.get("base_state", "vel")
        if mode not in BASE_STATE_MODES:
            raise SystemExit(f"{repo_id}: base_state must be one of {BASE_STATE_MODES}, got {mode!r}")
        amode = entry.get("base_action", "vel")
        if amode not in BASE_ACTION_MODES:
            raise SystemExit(f"{repo_id}: base_action must be one of {BASE_ACTION_MODES}, got {amode!r}")
        # odom 은 **퍼뮤테이션·스케일 전** 의 observation.state[:, 14:16] 을 적분한다.
        # 퍼뮤테이션이 있으면 팔 관절각을 적분해 베이스 목표에 더하고, 스케일이 있으면
        # 스케일된 샘플에 raw odom 을 더한다 -- 둘 다 조용히 틀린다. 지금은 겹치는
        # 매니페스트가 없지만 서드파티를 합본에 넣는 순간 터진다.
        if "odom" in (mode, amode):
            for key in ("action_perm", "state_perm", "state_select", "layout", "scale"):
                if entry.get(key) is not None:
                    raise SystemExit(
                        f"{repo_id}: base_state/base_action=odom 은 {key!r} 와 함께 쓸 수 없다. "
                        f"odom 은 퍼뮤테이션·스케일 전 열을 적분하므로 결과가 어긋난다.")
        root = entry.get("root")
        if delta_timestamps is None:
            probe = LeRobotDatasetMetadata(repo_id, root=root)
            delta_timestamps = resolve_delta_timestamps(cfg.policy, probe)
        # `episodes` is deliberately not passed through: in lerobot 0.4.1 it only narrows
        # the download, never the sampling. ConcatLeRobotDataset applies it for real.
        ds_kwargs = {}
        if entry.get("tolerance_s") is not None:
            ds_kwargs["tolerance_s"] = float(entry["tolerance_s"])
        ds = LeRobotDataset(
            repo_id,
            root=root,
            delta_timestamps=delta_timestamps,
            image_transforms=image_transforms,
            video_backend=cfg.dataset.video_backend,
            **ds_kwargs,
        )
        datasets.append(ds)
        episode_sets.append(entry.get("episodes"))
        perms.append(_index_map(entry))
        scales.append(_scale_map(entry))
        aliases = entry.get("task_aliases") or ([entry["task"]] if entry.get("task") else None)
        tasks.append(aliases)
        base_modes.append(mode)
        action_modes.append(amode)

    _check_compatible(datasets, perms, base_modes)

    # ── 재학습 데이터 플래그 (§1.1). 11항목 전부 같아야 하고, 열을 섞는 옵션과는 못 쓴다.
    flags = [{k: bool(e.get(k, False)) for k in DATA_FLAGS} for e in entries]
    any_flag = any(any(f.values()) for f in flags)
    if any_flag:
        odd = [entries[i]["repo_id"] for i, f in enumerate(flags) if f != flags[0]]
        if odd:
            raise SystemExit(
                f"{list(DATA_FLAGS)} 는 모든 항목에 같은 값으로 있어야 한다. "
                f"첫 항목 {flags[0]} 와 다른 항목: {odd}")
        if flags[0]["trim_idle"] or flags[0]["progress"]:
            for entry in entries:
                for key in ("action_perm", "state_perm", "state_select", "layout", "scale"):
                    if entry.get(key) is not None:
                        raise SystemExit(
                            f"{entry['repo_id']}: trim_idle/progress 는 {key!r} 와 함께 쓸 수 "
                            f"없다. motion_bounds 가 원 열(ARM, action[14:16]) 기준이라 열을 "
                            f"섞으면 동작 라벨이 조용히 어긋난다")

    # ``progress_start``: 항목마다 달라도 된다 (한 repo 를 「전체 과제」/「뒷부분만」 두 항목으로
    # 나눠 넣는 경우). progress 가 꺼져 있으면 쓰이지 않으므로 경고만 한다.
    progress_starts = []
    for entry in entries:
        v = float(entry.get("progress_start") or 0.0)
        if not 0.0 <= v < 1.0:
            raise SystemExit(f"{entry['repo_id']}: progress_start 는 0 ≤ v < 1 이어야 한다 (받은 값 {v})")
        if v and not flags[0]["progress"]:
            logging.warning(f"{entry['repo_id']}: progress_start={v} 는 progress 플래그가 꺼져 있어 무시된다")
        progress_starts.append(v)

    onehots = [entry.get("task_onehot") for entry in entries]
    if any(onehots):
        ks = {int(o[1]) for o in onehots if o}
        if not all(onehots) or len(ks) != 1:
            raise SystemExit("task_onehot 은 모든 항목에 같은 K 로 있어야 한다 (예: [i, 4])")
        for o in onehots:
            if not 0 <= int(o[0]) < int(o[1]):
                raise SystemExit(f"task_onehot {o}: 색인이 범위 밖")

    # ── 2라운드: ``env_stage_token`` (§94.7). 항목 전부 같은 값이어야 하고 ``task_onehot``
    # 이 필요하다. 플래그가 없으면 아래 분기는 전부 꺼지고 동작이 기존과 같다.
    env_tokens = [bool(e.get("env_stage_token", False)) for e in entries]
    env_stage_token = any(env_tokens)
    if env_stage_token:
        odd = [entries[i]["repo_id"] for i, v in enumerate(env_tokens) if v != env_tokens[0]]
        if odd:
            raise SystemExit(
                f"env_stage_token 은 모든 항목에 같은 값으로 있어야 한다 (다른 항목: {odd})")
        if not all(onehots):
            raise SystemExit("env_stage_token 은 task_onehot 이 있어야 한다 "
                             "-- 단계 원핫을 ENV 토큰으로 한 번 더 주는 플래그다")

    # ── 3라운드 후보: ``image_dropout`` (§94.10). 영상 키 목록이 필요한 검사만 데이터셋을
    # 만든 뒤 한 번 더 돈다 (위에서 이미 항목 수준 검사는 끝났다 -- 12개를 로드하기 전에
    # 거부하려고).
    image_dropout = _check_image_dropout(entries, list(datasets[0].meta.video_keys))

    concat = ConcatLeRobotDataset(datasets, perms, episode_sets, scales, tasks,
                                  base_modes, action_modes,
                                  onehots if any(onehots) else None,
                                  flags if any_flag else None,
                                  progress_starts if any(progress_starts) else None,
                                  env_stage_token, image_dropout, boundary_hold,
                                  stat_shares=stat_shares, state_dropout=state_dropout,
                                  action_space=action_space, state_free=state_free)
    # 5라운드 후보 기하 증강 (§94.30). 생성자 인자를 늘리지 않고 속성으로 붙인다 -- DataLoader 워커는
    # 이 객체가 만들어진 뒤 fork 되므로 그대로 따라간다. 플래그가 없으면 속성이 None 이라 __getitem__ 이
    # 한 줄도 다르게 돌지 않는다.
    concat.image_affine = _check_image_affine(entries, list(datasets[0].meta.video_keys))
    # spec 마다 한 줄 -- spec 1개면 예전 줄과 같은 글자(런처·문서의 역검증 grep 이 그대로 맞는다).
    for a in concat.image_affine or []:
        logging.info(f"  image_affine: keys={[k.split('.')[-1] for k in a['keys']]} p={a['p']:g} 회전 ±{a['degrees']:g}° "
                     f"이동 ±{a['translate'][0]:g}/{a['translate'][1]:g} 배율 {a['scale'][0]:g}~{a['scale'][1]:g} "
                     f"(채움 = 영상 채널 평균) -- 학습 전용, **채점·배포는 바뀌지 않는다**")
    drop_note = ""
    if image_dropout:
        order = ([IMAGE_DROPOUT_ALL] if IMAGE_DROPOUT_ALL in image_dropout
                 else [k for k in concat.image_keys if k in image_dropout])
        drop_note = " ".join(f"{k.split('.')[-1]} p={float(image_dropout[k]):g}" for k in order)
    for i, (entry, perm) in enumerate(zip(entries, perms, strict=True)):
        eps = episode_sets[i]
        n_ep = len(eps) if eps is not None else datasets[i].num_episodes
        note = ""
        if perm:
            bits = []
            if ACTION_KEY in perm:
                bits.append("action reordered")
            if STATE_KEY in perm and len(perm[STATE_KEY]) != 16:
                bits.append(f"state {len(perm[STATE_KEY])}D selected")
            elif STATE_KEY in perm:
                bits.append("state reordered")
            note = f"  [{', '.join(bits)}]"
        if entry.get("task_aliases"):
            note += f"  [task: {len(entry['task_aliases'])}개 표현 무작위]"
        elif entry.get("task"):
            note += f"  [task 고정: {entry['task'][:40]}...]"
        if entry.get("scale"):
            note += f"  [rescaled dims {sorted(int(k) for k in entry['scale'])}]"
        if entry.get("tolerance_s") is not None:
            note += f"  [tolerance_s={entry['tolerance_s']}]"
        if entry.get("task_onehot"):
            note += f"  [task_onehot={entry['task_onehot']}]"
        if env_stage_token:
            note += f"  [env_stage_token → {ENV_STATE_KEY} {int(onehots[i][1])}]"
        if drop_note:
            note += f"  [image_dropout {drop_note}]"
        if base_modes[i] != "vel":
            note += f"  [base_state={base_modes[i]}]"
        if action_modes[i] != "vel":
            note += f"  [base_action={action_modes[i]}]"
        if eps is not None:
            note += f"  [{datasets[i].num_episodes - n_ep} ep filtered out]"
        f = concat.flags[i]
        if f.get("trim_idle"):
            # boundary_hold 꼬리를 빼고 센다 -- 안 그러면 「트림이 얼마나 뺐나」 가 흐려진다.
            cut = int(concat.untrimmed[i]) - int(concat.core_lengths[i])
            note += f"  [trim_idle −{cut:,} frames]"
        drops = concat.dropped[i]
        if drops:
            note += f"  [{len(drops)} ep 드롭 {drops}]"
        if f.get("pad_hold"):
            note += "  [pad_hold]"
        if f.get("progress"):
            note += "  [progress → action 17D]"
            if progress_starts[i]:
                note += f"  [progress_start={progress_starts[i]:g}]"
        if action_space != "joint":
            r = concat.rel_eef_info[i]
            note += (f"  [action_space={action_space}: 통계 t {r['n_t']:,}×K (stride {r['stride']}) "
                     f"{r['seconds']:.1f}s 회전 최대 {r['max_rot_deg']:.1f}°]")
        if state_free:
            note += "  [state_free]"
        if boundary_hold is not None:
            # 플래그가 켜진 런에서는 **12항목 전부** 한 줄씩 찍는다 (끈 항목은 f=0 → +0).
            # 그래야 「어디에 몇 개 들어갔나」 를 로그만 보고 셀 수 있다.
            frac = float(boundary_hold[i])
            prev = concat.hold_prev[i]
            tail = (f" (직전 원핫 {prev} → 단계 {prev + 1}/{int(onehots[i][1])})"
                    if prev is not None else "")
            note += f"  [boundary_hold f={frac:g} → +{concat.hold_counts[i]:,} 샘플{tail}]"
        logging.info(
            f"  {entry['repo_id']:<60} {n_ep:>6} ep {concat.lengths[i]:>9,} frames{note}"
        )
    logging.info(f"  {'TOTAL':<60} {concat.num_episodes:>6} ep {concat.num_frames:>9,} frames")
    if any_flag:
        want = 16 + int(flags[0]["progress"])
        got = int(concat.meta.info["features"][ACTION_KEY]["shape"][0])
        assert got == want, f"action feature 가 {got}D 다 ({want}D 여야 한다)"
    if env_stage_token:
        # 「줬다」 가 아니라 「먹었다」: ENV feature 가 실제로 meta 에 들어갔는지 본다.
        # 키 이름이 한 글자라도 틀리면 FeatureType.ENV 가 안 붙고(utils.py:714) 토큰이
        # 조용히 안 생긴다 -- 그러면 1라운드와 똑같은 모델이 나온다.
        got = concat.meta.info["features"].get(ENV_STATE_KEY, {}).get("shape")
        want_k = int(onehots[0][1])
        assert list(got or []) == [want_k], f"{ENV_STATE_KEY} feature 가 {got} 다 ([{want_k}] 여야 한다)"
        logging.info(f"  env_stage_token: {ENV_STATE_KEY} {want_k}D 토큰 추가 "
                     f"(state {16 + want_k}D 의 원핫은 그대로 유지)")
    if image_dropout:
        # 「줬다」 가 아니라 「먹었다」: 해석된 결과(동전 몇 개를 어느 키에)를 찍는다.
        # 실제로 가려진 비율은 ``data_audit.py ⑨`` 가 샘플에서 역검증한다.
        mode = (f"{IMAGE_DROPOUT_ALL} (세 카메라 한 번의 동전)"
                if concat._drop_all is not None
                else ", ".join(f"{k} p={p:g}" for k, p in concat._drop_keys))
        logging.info(f"  image_dropout: {mode} -- 학습 샘플의 그 비율에서 영상 텐서를 0 으로 "
                     f"(정규화 통계는 그대로. **추론·채점에서는 가리지 않는다**)")
    if state_dropout is not None:
        # 「줬다」 가 아니라 「먹었다」: 해석된 p·칸·채움 값을 찍는다 (런처 역검증이 앞부분을 grep 한다).
        # 실제 드롭 비율·채움·나머지 칸 보존은 ``data_audit.py ⑫`` 가 샘플에서 역검증한다.
        logging.info(
            f"  state_dropout active: p={concat._sdrop_p:g} dims={state_dropout['dims']}"
            f"({len(concat._sdrop_dims)}) fill=집계 mean "
            f"[{', '.join(f'{v:.4f}' for v in concat._sdrop_fill.tolist())}] -- 학습 샘플의 그 비율에서 "
            f"{STATE_KEY}{concat._sdrop_dims} 를 정규화 후 0 으로 (그리퍼·베이스·원핫은 그대로. "
            f"**추론·채점에서는 지우지 않는다**)")
    if boundary_hold is not None:
        # 「줬다」 가 아니라 「먹었다」: 꼬리가 실제로 num_frames 에 들어갔는지 센다.
        n_hold = int(sum(concat.hold_counts))
        core = int(sum(concat.core_lengths))
        assert concat.num_frames == core + n_hold, (
            f"num_frames {concat.num_frames} != 코어 {core} + hold {n_hold}")
        on = [i for i, v in enumerate(boundary_hold) if v > 0]
        assert n_hold > 0, "boundary_hold 가 켜졌는데 hold 샘플이 0 개다"
        logging.info(
            f"  boundary_hold: f={float(boundary_hold[on[0]]):g}, {len(on)}/{len(entries)} 항목에서 "
            f"+{n_hold:,} 샘플 (코어 {core:,} → 총 {concat.num_frames:,}, {n_hold / core * 100:.1f}%) "
            f"-- 트림이 버린 앞쪽 정지 프레임을 **직전 단계 원핫**으로 되살린 「머물기」 샘플. "
            f"영상 드롭아웃은 이 샘플에 적용하지 않는다. **추론·채점은 바뀌지 않는다**")
    if action_space == "rel_eef":
        # 「줬다」 가 아니라 「먹었다」: 저장될 통계의 팔 칸이 관절 통계와 실제로 다른지, 그리퍼·베이스 칸은 같은지 본다.
        a_st = concat.meta.stats[ACTION_KEY]
        j_st = concat.joint_action_stats
        rest = [c for c in range(16) if c not in ARM]
        assert not np.allclose(np.asarray(a_st["mean"])[ARM], np.asarray(j_st["mean"])[ARM]), "팔 통계가 그대로다"
        assert np.allclose(np.asarray(a_st["mean"])[rest], np.asarray(j_st["mean"])[rest]), "그리퍼·베이스 통계가 바뀌었다"
        info = concat.rel_eef_info
        logging.info(
            f"  action_space=rel_eef active: action 팔 12칸 = 청크 시작 EEF 기준 [dp, rotvec] (eef_kin.relative), "
            f"그리퍼·베이스는 절대 그대로. 통계 재계산 {sum(r['n_t'] for r in info):,} t × K "
            f"({sum(r['n_values'] for r in info):,} 값) {sum(r['seconds'] for r in info):.1f}s · "
            f"상대 회전 최대 {max(r['max_rot_deg'] for r in info):.1f}° · 변위 최대 {max(r['max_dp_m'] for r in info):.3f} m · "
            f"mean[팔] [{', '.join(f'{v:.4f}' for v in np.asarray(a_st['mean'])[ARM])}] · "
            f"std[팔] [{', '.join(f'{v:.4f}' for v in np.asarray(a_st['std'])[ARM])}] -- 관절 통계는 {JOINT_ACTION_STATS_FILE}")
    if state_free:
        assert STATE_KEY not in concat.meta.info["features"] and STATE_KEY not in concat.meta.stats, \
            "state_free 인데 state 가 features/stats 에 남았다"
        logging.info(f"  state_free active: {STATE_KEY} 를 features·stats 에서 뺐다 -- 정책 입력에 state 없음 "
                     f"(robot_state 투영층·토큰 없음). 샘플의 {STATE_KEY} 는 (1,) 0 자리표시 (ACT .device 용, 값은 안 읽힌다)")
    if state_mask is not None:
        _apply_state_mask(concat.meta, state_mask)
        std = np.asarray(concat.meta.stats[STATE_KEY]["std"], dtype=np.float64)
        # 「줬다」 가 아니라 「먹었다」: 저장될 통계에서 실제로 그 칸이 큰지 본다.
        assert all(std[d] == STATE_MASK_STD for d in state_mask), std[state_mask]
        others = [d for d in range(16) if d not in state_mask]
        assert float(std[others].max()) < 1e3, f"마스크 밖 칸까지 커졌다: {std[others]}"
        logging.info(
            f"  mask_state_dims {state_mask}: {STATE_KEY} std[{','.join(map(str, state_mask))}] "
            f"= {STATE_MASK_STD:g} (평균 그대로) -- 정규화 뒤 그 칸이 사실상 상수가 된다. "
            f"통계가 체크포인트 전처리기에 실려 가므로 **학습·채점·배포에서 같은 마스크** (§94.22)")
    return concat


def _check_compatible(datasets: list[LeRobotDataset], maps: list[dict | None],
                      base_modes: list[str] | None = None) -> None:
    """Fail loudly on the mismatches that would otherwise train silently-wrong models.

    Shapes are compared *after* the per-dataset column selection, since that is what the
    policy actually sees.

    예외 하나: ``base_state="zero"`` 인 항목의 ``observation.state`` 는 베이스 두 칸이
    없어도(14D) 받는다 -- ``apply_base_state`` 가 0 으로 패딩하고 ``_pad_state_stats`` 가
    통계를 맞춘다. 그 두 칸은 zero 모드에서 어차피 0 이므로 정보 손실이 없다.
    """
    ref = datasets[0].meta
    modes = base_modes or ["vel"] * len(datasets)
    if int(ref.features[STATE_KEY]["shape"][0]) < 16 and "zero" in modes:
        raise SystemExit(
            f"{datasets[0].repo_id}: 매니페스트 **첫 항목**의 observation.state 가 16D 보다 작다. "
            f"meta 의 feature 모양·names 는 첫 항목에서 가져오므로 16D 항목을 첫 번째로 둬라")
    for ds, index_map, mode in zip(datasets, maps, modes, strict=True):
        if ds.meta.fps != ref.fps:
            raise SystemExit(f"{ds.repo_id}: fps {ds.meta.fps} != {ref.fps}")
        if sorted(ds.meta.camera_keys) != sorted(ref.camera_keys):
            raise SystemExit(f"{ds.repo_id}: cameras {ds.meta.camera_keys} != {ref.camera_keys}")
        for key in (ACTION_KEY, STATE_KEY):
            got = ds.meta.features[key]["shape"][0]
            if index_map and key in index_map:
                got = len(index_map[key])
            want = ref.features[key]["shape"][0]
            if key == STATE_KEY and mode == "zero" and got < want and got >= 14:
                logging.info(f"{ds.repo_id}: observation.state {got}D → base_state=zero 가 "
                             f"{want}D 로 0 패딩한다")
                continue
            if got != want:
                raise SystemExit(
                    f"{ds.repo_id}: {key} shape ({got},) != ({want},)"
                    + ("  -- add a state_select/action_perm for it" if not index_map else "")
                )


def _pin_local_device() -> None:
    """Make this rank build its model on its own GPU instead of everyone piling onto one.

    ``make_policy`` ends with ``policy.to(cfg.device)`` (``policies/factory.py:305``) and
    ``cfg.device`` is a bare ``"cuda"``, which means the *current* device -- 0 for every
    rank. So all seven ranks allocate the 450M model on one card, accelerate then moves them
    to their own, and the caching allocator never returns that first allocation: ~1.2 GB per
    rank stays stranded, leaving one card ~8 GB heavier and close to OOM.

    ``CUDA_VISIBLE_DEVICES`` does not fix this -- it only changes *which* physical card ends
    up as device 0, so the pile just moves there. Naming the device explicitly does fix it,
    which is why this rewrites ``--policy.device`` to ``cuda:<local_rank>`` before draccus
    parses. (Newer lerobot uses ``accelerator.device`` here; 0.4.1 does not, and upgrading
    is not an option while Isaac Sim pins numpy 1.26.)
    """
    if not torch.cuda.is_available():
        return
    local_rank = None
    for var in ("LOCAL_RANK", "ACCELERATE_LOCAL_PROCESS_INDEX", "SLURM_LOCALID"):
        value = os.environ.get(var)
        if value is not None and value.isdigit():
            local_rank = int(value)
            break
    if local_rank is None or local_rank >= torch.cuda.device_count():
        return

    torch.cuda.set_device(local_rank)
    target = f"cuda:{local_rank}"
    for i, arg in enumerate(sys.argv):
        if arg.startswith("--policy.device="):
            sys.argv[i] = f"--policy.device={target}"
            return
        if arg == "--policy.device" and i + 1 < len(sys.argv):
            sys.argv[i + 1] = target
            return
    sys.argv.append(f"--policy.device={target}")


def main() -> None:
    _pin_local_device()
    manifest_path = _pop_arg("--multi.manifest")
    recycle_batches = int(_pop_arg("--multi.recycle-batches", "250"))
    # §94.49 (J37·J37a). lerobot 0.4.1 SmolVLA 는 VLM 텍스트·expert 를 bf16 가중치로 만들고 AdamW 가
    # 그 bf16 을 직접 갱신한다(fp32 마스터 없음) -- J18 실측: 감쇠 뒤 15K 동안 expert bf16 원소의
    # 10% 만 값이 바뀜(fp32 파라미터는 100%). 그래서 학습만 fp32 로 돌리는 옵션과, 언프리즈한 VLM
    # 에만 작은 lr 을 주는 옵션을 둔다. 둘 다 기본 꺼짐 -- 없으면 동작 불변.
    policy_fp32 = _pop_arg("--multi.policy-fp32", "false").lower() in ("1", "true", "yes")
    vlm_lr_raw = _pop_arg("--multi.vlm-lr", "")
    vlm_lr = float(vlm_lr_raw) if vlm_lr_raw else None
    if vlm_lr is not None and not (math.isfinite(vlm_lr) and vlm_lr > 0):
        raise SystemExit(f"--multi.vlm-lr 는 유한한 양수여야 한다 (받은 값 {vlm_lr_raw!r})")
    # §94.50 (J38) SmolVLA ActionQuery -- scripts/smolvla_action_query.py. 0 이면 꺼짐.
    action_queries = int(_pop_arg("--multi.action-queries", "0"))
    # §94.63 ACT 단계별 출력 헤드 -- scripts/act_stage_heads.py. 매니페스트 task_onehot 의 K 를 쓴다.
    stage_heads = _pop_arg("--multi.stage-heads", "false").lower() in ("1", "true", "yes")
    # §94.51 (J39) lr 스케줄 -- 정책 기본 옵티마이저(ACT 는 백본 1e-5 그룹 포함)를 **그대로** 두고 스케줄러만 바꾼다.
    # `--use_policy_training_preset=false` 는 lerobot 이 policy.parameters() 로 옵티마이저를 만들어 백본 그룹이 사라지므로 쓰지 않는다.
    # 형식: cosine:<최종 배수>[:<warmup step>]  예) cosine:0.1  → 60K 에 걸쳐 기준 lr 의 1.0 → 0.1 배
    lr_schedule = _parse_lr_schedule(_pop_arg("--multi.lr-schedule", ""))
    if action_queries < 0:
        raise SystemExit(f"--multi.action-queries 는 0 이상 (받은 값 {action_queries})")
    entries = load_manifest(manifest_path)

    # draccus requires dataset.repo_id even though make_dataset is overridden below.
    # Point it at the first entry so its root/revision defaults stay coherent in the log.
    if not any(a.startswith("--dataset.repo_id") for a in sys.argv):
        sys.argv.append(f"--dataset.repo_id={entries[0]['repo_id']}")
        if entries[0].get("root"):
            sys.argv.append(f"--dataset.root={entries[0]['root']}")
    weights = [float(e.get("weight", 1.0)) for e in entries]
    # ``balance: true`` 는 가중치가 모두 같아도 **데이터셋별 몫**으로 뽑게 한다 (프레임 수 비례가 아니라).
    # 단일 모델(T7)에서 task06 이 프레임 수로 절반을 먹는 것을 막는다.
    use_weights = (any(w != weights[0] for w in weights)
                   or any(e.get("balance") for e in entries))

    holder: dict[str, ConcatLeRobotDataset] = {}

    def make_dataset(cfg):
        logging.info(f"Creating {len(entries)} datasets from {manifest_path}")
        dataset = build_dataset(cfg, entries)
        holder["dataset"] = dataset
        return dataset

    def _manifest_target() -> tuple[Path | None, str]:
        out = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--output_dir=")), None)
        return (Path(out) if out else None), json.dumps(entries, indent=1, ensure_ascii=False)

    def _save_manifest_copy() -> None:
        """매니페스트를 ``<output_dir>/multi_manifest.json`` 에 남긴다.

        ``--multi.manifest`` 는 draccus 파싱 전에 argv 에서 지워지므로 저장된
        ``train_config.json`` 에 안 남는다 -- 그러면 체크포인트만 보고 이 정책의 베이스
        입출력이 위치인지 속도인지 알 수 없고 채점 쪽이 조용히 틀린다 (docs §50).

        **make_dataset 시점에 쓴다.** 더 일찍 쓰려고 디렉터리를 미리 만들면 lerobot 이
        「already exists and resume is False」 로 거부한다 (``lerobot_train.py:143``) --
        실제로 그 버그를 냈다.
        """
        d, payload = _manifest_target()
        if d is None:
            return

        def _write_when_ready() -> None:
            # lerobot 은 output_dir 을 **첫 체크포인트 저장 때** 만든다. 우리가 미리 만들면
            # "already exists and resume is False" 로 학습이 죽는다(실제로 겪었다).
            # 그래서 생기기를 기다렸다가 쓴다. 상한 4시간, 30초 간격.
            for _ in range(1440):
                try:
                    if d.exists():
                        (d / "multi_manifest.json").write_text(payload, encoding="utf-8")
                        _write_joint_stats(d)
                        return
                except OSError as exc:
                    logging.warning(f"매니페스트 사본을 못 남겼다: {exc}")
                    return
                time.sleep(30)

        threading.Thread(target=_write_when_ready, daemon=True).start()

    def _write_joint_stats(d: Path) -> None:
        """rel_eef 런이면 관절 공간 action 통계(16D)를 ``<output_dir>/joint_action_stats.json`` 에 남긴다.

        로봇 어댑터가 쓴다. 정규화 통계(체크포인트 전처리기)는 상대 EEF 라 관절 범위를 알 수 없다.
        플래그가 없으면 ``joint_action_stats`` 가 None 이라 아무것도 쓰지 않는다.
        """
        ds = holder.get("dataset")
        js = getattr(ds, "joint_action_stats", None)
        if js is None:
            return
        names = ds.datasets[0].meta.features[ACTION_KEY].get("names")
        payload = {"action_space": ds.action_space, "state_free": ds.state_free,
                   "note": "관절 공간 action 통계 (rel_eef 정규화 전, 같은 count·stats_by_weight 가중, std floor 적용)",
                   "names": list(names) if isinstance(names, list) else names,
                   **{k: np.asarray(js[k], dtype=np.float64).tolist() for k in ("mean", "std", "min", "max")}}
        (d / JOINT_ACTION_STATS_FILE).write_text(json.dumps(payload, indent=1, ensure_ascii=False), encoding="utf-8")

    _orig_make_dataset = make_dataset

    def make_dataset(*a, **kw):             # noqa: F811 -- 사본 저장을 끼운다
        _save_manifest_copy()
        return _orig_make_dataset(*a, **kw)

    lerobot_train.make_dataset = make_dataset
    # ActionQuery 안전망은 플래그와 무관하게 늘 건다 -- 플래그 없이 J38 체크포인트를 resume 해도 쿼리가 실리고(훅),
    # 실리지 않았으면 멈춘다(verify). 쿼리 키가 없는 체크포인트에는 무동작 (codex 10/12, §94.50).
    _install_action_query_guard()
    sh_k = 0
    if stage_heads:
        ks = {int(e["task_onehot"][1]) for e in entries if e.get("task_onehot")}
        if len(ks) != 1 or not all(e.get("task_onehot") for e in entries):
            raise SystemExit("--multi.stage-heads 는 모든 항목에 같은 K 의 task_onehot 이 필요하다 (단계를 원핫 칸에서 읽는다)")
        if any(e.get("env_stage_token") or e.get("boundary_hold") for e in entries):
            raise SystemExit("--multi.stage-heads 는 env_stage_token·boundary_hold 와 같이 검증하지 않았다")
        if any(e.get("state_free") for e in entries):
            raise SystemExit("--multi.stage-heads 는 state_free 와 같이 못 쓴다 -- 단계를 state 마지막 K 칸에서 읽는다")
        sh_k = ks.pop()
    _install_stage_heads(sh_k)  # 플래그 없이도 load hook 은 건다 (resume·채점 안전망)
    if policy_fp32 or vlm_lr is not None or action_queries:
        _install_policy_hooks(policy_fp32, vlm_lr, action_queries)
    if lr_schedule is not None:
        _install_lr_schedule(*lr_schedule)  # 가장 바깥 -- 그룹 지정(vlm_lr) 뒤의 옵티마이저에 건다

    # The wrapper carries two independent jobs: weighted sampling, and bounding how long a
    # worker lives. Either one alone is reason enough to install it -- recycling must not
    # quietly do nothing just because every dataset happens to share a weight.
    if use_weights or recycle_batches > 0:
        real_dataloader = torch_data.DataLoader

        class WeightedDataLoader(real_dataloader):
            def __init__(self, dataset, *args, sampler=None, shuffle=False, **kwargs):
                concat = holder.get("dataset")
                if sampler is None and concat is not None and dataset is concat:
                    batch_size = kwargs.get("batch_size") or 1
                    num_samples = (
                        recycle_batches * batch_size if recycle_batches > 0 else len(concat)
                    )
                    if use_weights:
                        per_frame = concat.sample_weights(weights)
                    else:
                        per_frame = torch.ones(len(concat), dtype=torch.double)
                    sampler = WeightedRandomSampler(
                        per_frame, num_samples=num_samples, replacement=True
                    )
                    shuffle = False
                    if recycle_batches > 0:
                        logging.info(
                            f"Workers recycle every {recycle_batches} batches"
                            " (bounds per-worker memory growth)"
                        )
                    if use_weights:
                        logging.info("Weighted sampling active: " + ", ".join(
                            f"{e['repo_id'].split('/')[-1]}={w:g}"
                            for e, w in zip(entries, weights, strict=True)
                        ))
                super().__init__(dataset, *args, sampler=sampler, shuffle=shuffle, **kwargs)

        torch_data.DataLoader = WeightedDataLoader

    try:
        lerobot_train.train()
    finally:
        # 학습이 첫 저장 직후 끝나면(``steps == save_freq``) 위 스레드의 30 s 폴링이 output_dir 이
        # 생긴 뒤 프로세스가 끝나기 전에 못 돈다 -- 5라운드 4런 중 3런이 사본 없이 끝났다(10/08).
        # 끝날 때 한 번 더, 동기로 쓴다. 사본이 없으면 채점 도구(원핫 K·진행도 플래그)가 전부 거부한다.
        d, payload = _manifest_target()
        if d is not None and d.exists() and not (d / "multi_manifest.json").exists():
            try:
                (d / "multi_manifest.json").write_text(payload, encoding="utf-8")
                logging.info(f"매니페스트 사본을 종료 시점에 남겼다: {d / 'multi_manifest.json'}")
            except OSError as exc:
                logging.warning(f"매니페스트 사본을 못 남겼다: {exc}")
        if d is not None and d.exists() and not (d / JOINT_ACTION_STATS_FILE).exists():
            try:
                _write_joint_stats(d)
            except OSError as exc:
                logging.warning(f"{JOINT_ACTION_STATS_FILE} 를 못 남겼다: {exc}")
        dataset = holder.get("dataset")
        if dataset is not None:
            logging.info(dataset.skip_report())


if __name__ == "__main__":
    main()
