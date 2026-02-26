---
created: 
updated: 
tags:
---
>[!abstract] Summary

>[!info] Keywords

>[!question]

>[!quote] References
[Blog | Git Commit Message Convention](https://velog.io/@archivvonjang/Git-Commit-Message-Convention)
# Commit Format
```git
<title> Type: Subject
// blank line
<body> 본문
// blank line
<footer> 꼬리말
```

## Type

| Tag Name         | Description                                                     |
| ---------------- | --------------------------------------------------------------- |
| Feat             | 새로운 기능 추가                                                       |
| Fix              | 버그 수정                                                           |
| Design           | CSS 등 사용자 UI 디자인 변경                                             |
| !BREAKING CHANGE | 커다란 API 변경                                                      |
| !HOTFIX          | 급하게 치명적인 버그 수정                                                  |
| Style            | 코드 포맷 변경, 세미 콜론 누락, 코드 수정이 없는 경우                                |
| Refactor         | Production Code 리팩토링                                            |
| Comment          | 필요한 주석 추가 및 변경                                                  |
| Docs             | 문서 수정                                                           |
| Test             | 테스트 코드, 리팩토링 테스트 코드 추가.Production Code (실제로 사용하는 코드) 변경 없음      |
| Chore            | 빌드 업무 수정, 패키지 매니저 수정, 패키지 관리자 구성 등 업데이트. Production Code 변경 없음. |
| Rename           | 파일 혹은 폴더 명을 수정하거나 옮기는 작업만인 경우                                   |
| Remove           | 파일을 삭제하는 작업만 수행한 경우                                             |
|                  |                                                                 |
## Subject
- 제목은 50글자 이내로 작성한다.
- 첫 글자는 대문자로 작성한다.
- 마침표 및 특수기호는 사용하지 않는다.
- 가급적 영어를 사용하고, 동사 원형을 가장 앞에 명령어로 작성한다.
- 과거 시제는 사용하지 않는다.
- 간결하고 개조식 구문으로 작성한다.
```git
Fixed -> Fix
Added -> Add
Modified -> Modify
```

## Body
- 72자 이내로 작성한다.
- 최대한 상세히 작성한다. (코드의 변경 이유를 명확히 작성할수록 좋다.)
- 어떻게 변경했는지보다 무엇을, 왜 변경했는지 작성한다.
- 가급적 영어를 사용하되, 한글도 허용한다.

## Footer
- Optional
- issue tracker ID 명시하고 싶은 경우에 작성
- 유형: `#이슈 번호` 형식으로 작성
- 여러 개의 이슈 번호는 쉼표(,)로 구분
- issue tracker 유형은 다음 중 하나를 사용
	- `Fixes` : 이슈 수정 중 (아직 해결되지 않은 경우)
	- `Resolves` : 이슈를 해결했을 때 사용
	- `Ref` : 참고할 이슈가 있는 경우
	- `Related to` : 해당 커밋에 관련된 이슈 번호 (아직 해결되지 않은 경우)
```git
Fixes: #45 Related to: #34, #23
```

## 예시
```git
Feat: Summarize changes in around 50 characters or less

More detailed explanatory text, if necessary. Wrap it to about 72
characters or so. In some contexts, the first line is treated as the
subject of the commit and the rest of the text as the body. The
blank line separating the summary from the body is critical (unless
you omit the body entirely); various tools like `log`, `shortlog`
and `rebase` can get confused if you run the two together.

Explain the problem that this commit is solving. Focus on why you
are making this change as opposed to how (the code explains that).
Are there side effects or other unintuitive consequences of this
change? Here's the place to explain them.

Further paragraphs come after blank lines.

- Bullet points are okay, too

- Typically a hyphen or asterisk is used for the bullet, preceded
by a single space, with blank lines in between, but conventions
vary here

If you use an issue tracker, put references to them at the bottom,
like this:

Resolves: #123
See also: #456, #789
```