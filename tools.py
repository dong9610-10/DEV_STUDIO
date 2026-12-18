from storage import load_data, save_data


def success(**data):
    return {"ok": True, "data": data}


def failure(code, message):
    return {"ok": False, "error": {"code": code, "message": message}}


def find(records, record_id):
    return next((record for record in records if record["id"] == record_id), None)


def valid_text(value):
    return isinstance(value, str) and bool(value.strip())


# 허용 값. STATUSES의 순서가 곧 진행 순서다(TODO → IN_PROGRESS → DONE).
STATUSES = ("TODO", "IN_PROGRESS", "DONE")
PRIORITIES = ("LOW", "MEDIUM", "HIGH")


def summarize(issue):
    """조회 결과에 담을 항목만 고른다(ID·제목·상태·우선순위)."""
    return {key: issue[key] for key in ("id", "title", "status", "priority")}


def next_id(records, prefix):
    used = {record["id"] for record in records}
    number = 1
    while f"{prefix}-{number:03d}" in used:
        number += 1
    return f"{prefix}-{number:03d}"


def list_issues(project_id: str, status: str | None = None) -> dict:
    """프로젝트의 이슈 목록을 조회하며 상태를 선택해 필터링할 수 있다."""
    data = load_data()
    if find(data["projects"], project_id) is None:
        return failure("NOT_FOUND", f"프로젝트 {project_id}를 찾을 수 없습니다.")
    if status is not None and status not in STATUSES:
        return failure(
            "INVALID_INPUT",
            f"상태는 {', '.join(STATUSES)} 중 하나여야 합니다. 입력값: {status!r}",
        )

    issues = [
        summarize(issue)
        for issue in data["issues"]
        if issue["project_id"] == project_id
        and (status is None or issue["status"] == status)
    ]
    # 읽기 전용: save_data를 호출하지 않는다.
    return success(project_id=project_id, status=status, count=len(issues), issues=issues)


def create_issue(project_id: str, title: str, priority: str) -> dict:
    """프로젝트에 TODO 이슈를 등록한다. 우선순위는 LOW, MEDIUM, HIGH다."""
    data = load_data()
    if find(data["projects"], project_id) is None:
        return failure("NOT_FOUND", f"프로젝트 {project_id}를 찾을 수 없습니다.")
    if not valid_text(title):
        return failure("INVALID_INPUT", "제목은 비어 있을 수 없습니다.")
    if priority not in PRIORITIES:
        return failure(
            "INVALID_INPUT",
            f"우선순위는 {', '.join(PRIORITIES)} 중 하나여야 합니다. 입력값: {priority!r}",
        )

    # 검증을 모두 통과한 뒤에만 한 건을 추가하고 저장한다.
    issue = {
        "id": next_id(data["issues"], "ISSUE"),
        "project_id": project_id,
        "title": title.strip(),
        "status": "TODO",
        "priority": priority,
    }
    data["issues"].append(issue)
    save_data(data)
    return success(**issue)


def update_issue_status(issue_id: str, new_status: str) -> dict:
    """이슈 상태를 TODO에서 IN_PROGRESS, IN_PROGRESS에서 DONE으로 진행한다."""
    data = load_data()
    issue = find(data["issues"], issue_id)
    if issue is None:
        return failure("NOT_FOUND", f"이슈 {issue_id}를 찾을 수 없습니다.")
    if new_status not in STATUSES:
        return failure(
            "INVALID_INPUT",
            f"상태는 {', '.join(STATUSES)} 중 하나여야 합니다. 입력값: {new_status!r}",
        )

    previous_status = issue["status"]
    # 같은 상태를 다시 요청하면 저장하지 않고 성공으로 처리한다.
    if new_status == previous_status:
        return success(
            issue_id=issue_id,
            previous_status=previous_status,
            new_status=new_status,
            changed=False,
        )
    # 바로 다음 단계로 가는 경우만 허용한다. 건너뛰기와 역행은 모두 거절한다.
    if STATUSES.index(new_status) != STATUSES.index(previous_status) + 1:
        return failure(
            "INVALID_TRANSITION",
            f"{previous_status}에서 {new_status}(으)로 바로 변경할 수 없습니다. "
            f"진행 순서는 {' → '.join(STATUSES)}입니다.",
        )

    issue["status"] = new_status
    save_data(data)
    return success(
        issue_id=issue_id,
        previous_status=previous_status,
        new_status=new_status,
        changed=True,
    )


DOMAIN_TOOLS = (list_issues, create_issue, update_issue_status)
