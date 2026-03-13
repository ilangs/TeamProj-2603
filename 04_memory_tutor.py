import os, json, dotenv
from typing import TypedDict, List, Dict
from pydantic import BaseModel, Field

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, END
from langgraph.checkpoint.sqlite import SqliteSaver # 💡 핵심: 체크포인터 추가

dotenv.load_dotenv()

# ==========================================
# 1. 상태 및 평가 구조 정의
# ==========================================
class EvaluationResult(BaseModel):
    is_correct: bool = Field(description="정답 여부")
    score: int = Field(description="점수")
    feedback: str = Field(description="피드백")
    error_type: str = Field(default="없음")

class TutorState(TypedDict):
    lesson_material: List[Dict]
    work_book: List[Dict]
    current_chapter: int
    student_name: str
    messages: List[Dict]
    evaluation: Dict
    next_step: str

# ==========================================
# 2. 노드 함수 (기존 로직과 동일하되 상태만 업데이트)
# ==========================================
def lesson_node(state: TutorState):
    print("\n[에이전트] 👨‍🏫 개념 설명 진행 중...")
    # (실제 구현 시 LLM 호출 로직이 들어갑니다. 생략형으로 구조만 보여드립니다.)
    response = f"안녕 {state['student_name']}! 오늘은 혼합 계산을 배울 거야. 이해했니?"
    state["messages"].append({"role": "assistant", "content": response})
    return {"messages": state["messages"]}

def assessment_node(state: TutorState):
    print("\n[에이전트] 📝 평가 진행 중...")
    student_answer = state["messages"][-1]["content"] if state["messages"] else ""
    
    # 임시 채점 로직 (실제로는 LLM 구조화 출력 사용)
    score = 100 if "51" in student_answer else 40
    feedback = "완벽해!" if score == 100 else "다시 생각해보자."
    
    eval_dump = {"is_correct": score == 100, "score": score, "feedback": feedback, "error_type": "계산오류" if score < 100 else "없음"}
    state["evaluation"] = eval_dump
    state["messages"].append({"role": "assistant", "content": feedback})
    return {"evaluation": state["evaluation"], "messages": state["messages"]}

def router_node(state: TutorState):
    score = state["evaluation"].get("score", 0)
    if score >= 80:
        return {"next_step": "end"}
    else:
        return {"next_step": "retry"}

# ==========================================
# 3. 그래프 조립 및 ✨ Checkpointer 연결
# ==========================================
workflow = StateGraph(TutorState)
workflow.add_node("lesson", lesson_node)
workflow.add_node("assess", assessment_node)
workflow.add_node("router", router_node)

workflow.set_entry_point("lesson")
workflow.add_edge("lesson", "assess")
workflow.add_edge("assess", "router")
workflow.add_conditional_edges("router", lambda x: x["next_step"], {"retry": "lesson", "end": END})

# 💡 데이터베이스 연결 (로컬 파일인 checkpoints.sqlite에 상태가 영구 저장됨)
memory = SqliteSaver.from_conn_string("checkpoints.sqlite")
app = workflow.compile(checkpointer=memory)

# ==========================================
# 4. 세션 복구 및 실행 테스트
# ==========================================
if __name__ == "__main__":
    # 💡 고유한 학생 식별자 (실제 서비스에서는 로그인 정보와 매핑)
    config = {"configurable": {"thread_id": "student_jimin_001"}}
    
    # DB에서 현재 상태를 불러옵니다.
    current_state = app.get_state(config)
    
    if not current_state.values:
        print("▶ 새로운 학생입니다. 초기 상태를 설정합니다.")
        initial_state: TutorState = {
            "lesson_material": [{"concepts": ["혼합 계산 개념"]}],
            "work_book": [{"example_problems": ["문제: 6 * 8 + (13 - 4) / 3"]}],
            "current_chapter": 0,
            "student_name": "지민",
            "messages": [],
            "evaluation": {},
            "next_step": ""
        }
        # 초기 상태로 그래프 실행 (설명 노드까지 진행)
        app.invoke(initial_state, config)
    else:
        print("▶ 기존 학습 기록을 불러왔습니다. 이어서 학습을 시작합니다.")
        print(f"현재 누적된 메시지 수: {len(current_state.values['messages'])}개")

    # 학생의 입력을 받아 이어서 실행 (Assess Node로 이동)
    user_input = input("\n지민(학생) 입력 (정답 51을 넣거나 오답을 넣어보세요): ")
    
    # 💡 이미 DB에 상태가 있으므로, 새로운 입력값만 전달하면 그래프가 알아서 멈춘 곳부터 이어갑니다.
    app.invoke({"messages": [{"role": "user", "content": user_input}]}, config)
    
    print("\n--- DB에 저장된 최종 학습 상태 ---")
    final_state = app.get_state(config)
    print(f"최종 평가 점수: {final_state.values['evaluation'].get('score')}")