# 데이터셋 녹화 & 시각화 트러블슈팅

LeRobot 데이터셋 녹화 및 `lerobot_dataset_viz` 사용 과정에서 발생한 이슈 정리.

---

## 이슈 목록

### 1. `FileExistsError: File exists: 'data'`

**증상**:
```
FileExistsError: [Errno 17] File exists: 'data'
```
`record.enabled=true`로 실행하면 `Recorder.__init__`에서 크래시.

**원인**: `recorder.py`에서 `LeRobotDataset.create(root=Path("data"), ...)` 형태로 호출했는데, LeRobot 0.4.1은 `root`를 부모 디렉토리가 아니라 **데이터셋 디렉토리 자체**로 취급한다. `data/`가 이미 존재하므로 `mkdir(exist_ok=False)` 실패.

**해결**: `recorder.py`에서 `root=root_path` → `root=ds_root`로 변경.

```python
# Before (bug)
self._dataset = LeRobotDataset.create(root=root_path, ...)  # Path("data")

# After (fix)
ds_root = root_path / repo_id  # Path("data/jwhong1209/task_name")
self._dataset = LeRobotDataset.create(root=ds_root, ...)
```

로드(재개) 경우도 동일하게 `root=ds_root` 사용.

---

### 2. `lerobot_dataset_viz` 옵션 오류

**증상**:
```
lerobot_dataset_viz.py: error: unrecognized arguments: --display-compressed-images 0
```

**원인**: `--display-compressed-images` 옵션이 LeRobot 0.4.1에서 제거됨.

**해결**: 해당 옵션 없이 실행.

```bash
uv run python -m lerobot.scripts.lerobot_dataset_viz \
  --repo-id jwhong1209/stationary_transfer_cube \
  --root data/jwhong1209/stationary_transfer_cube \
  --episode-index 0
```

---

### 3. `lerobot_dataset_viz` 로컬 경로 오류

**증상**:
```
FileNotFoundError: [Errno 2] No such file or directory: 'data/meta/info.json'
```
이후 HuggingFace Hub로 fallback하여 `RepositoryNotFoundError` 발생.

**원인**: LeRobot 0.4.1의 `--root`는 부모 디렉토리가 아니라 **데이터셋 디렉토리 자체**를 지정해야 한다. `--root data`로 넘기면 `data/meta/info.json`을 찾으므로 실패.

**해결**: `--root`에 `{root}/{hf_user}/{task_name}` 전체 경로 지정. `lerobot-edit-dataset`도 동일.

```bash
# Wrong
--root data

# Correct
--root data/jwhong1209/stationary_transfer_cube
```

---

### 4. `meta/episodes/` 디렉토리 없음 (Isaac Sim)

**증상**:
```
FileNotFoundError: Provided directory does not contain any parquet file:
  data/jwhong1209/stationary_transfer_cube/meta/episodes
```
데이터 parquet, 영상 MP4는 정상 저장됐지만 viz 실패.

**원인**: LeRobot 0.4.1의 `LeRobotDatasetMetadata`는 episode 메타데이터를 `metadata_buffer_size=10` 단위로 배치 flush한다. 에피소드가 10개 미만이면 `meta/episodes/` 파일이 디스크에 기록되지 않는다.

`LeRobotDataset`에 `__del__`이 있어서 객체 소멸 시 자동으로 `_flush_metadata_buffer()`가 호출되지만, Isaac Sim의 `simulation_app.close()`가 Python 정상 종료 흐름을 방해해 `__del__`이 실행되지 않는다. MuJoCo는 정상 종료되어 `__del__`이 동작하므로 같은 코드에서도 문제가 없었음.

**해결**: `recorder.py`의 `save_episode()`에서 `finalize()`를 명시적으로 호출.

```python
def save_episode(self) -> None:
    self._dataset.save_episode()
    self._dataset.finalize()  # meta/episodes/ flush 보장
    self._frame_count = 0
```

**참고**: `finalize()`는 LeRobot 공식 문서에서도 데이터 수집 완료 후 반드시 호출하도록 명시되어 있음.
```
Close the parquet writers. This function needs to be called after data
collection/conversion, else footer metadata won't be written to the parquet files.
```
