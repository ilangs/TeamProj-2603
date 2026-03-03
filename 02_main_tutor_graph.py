import os, json, dotenv
from typing import TypedDict, List, Dict
from pydantic import BaseModel, Field

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langgraph.graph import StateGraph, END

# 환경 설정 로드
dotenv.load_dotenv()

# ==========================================
# 1. 상태(State) 및 데이터 구조 정의
# ==========================================
class EvaluationResult(BaseModel):
    is_correct: bool = Field(description="정답 여부 (True/False)")
    score: int = Field(description="100점 만점 기준 점수")
    feedback: str = Field(description="학생에게 전달할 피드백")
    error_type: str = Field(description="오류 유형 (없음/계산실수/순서오류 등)", default="없음")

class TutorState(TypedDict):
    lesson_material: List[Dict]  # 교과서 데이터
    work_book: List[Dict]        # 문제집 데이터
    teacher_tips: str            # 교사용 지도서 팁 (전체적인 오답 분석용)
    current_chapter: int         # 현재 차시
    student_name: str            # 학생 이름
    messages: List[Dict]         # 대화 기록
    evaluation: Dict             # 평가 결과
    next_step: str               # 라우터가 결정할 다음 경로

# ==========================================
# 2. 노드(Node) 함수 정의
# ==========================================

def lesson_node(state: TutorState):
    print("\n[에이전트] 👨‍🏫 개념 설명 중...")
    chapter_idx = state["current_chapter"]
    current_lesson = state["lesson_material"][chapter_idx]
    
    # 이전 평가에서 틀려서 다시 온 경우, 피드백을 반영
    is_retry = len(state["evaluation"]) > 0 and state["evaluation"].get("score", 100) < 80
    
    llm = ChatOpenAI(model="gpt-4o", temperature=0.4)
    
    system_prompt = """당신은 초등학교 5학년 수학 선생님입니다. 학생 이름은 {student_name}입니다.
    [학습 자료]를 바탕으로 친절하게 설명해주세요. 마지막엔 질문으로 학생의 대답을 유도하세요.
    수식은 자연스럽게 읽어주듯 표현하세요.
    
    재학습 여부: {is_retry}
    (만약 재학습이라면, 이전 평가 피드백을 가볍게 언급하며 다시 한번 핵심을 짚어주세요.)
    
    [학습 자료]
    - 핵심 개념: {concepts}
    """
    prompt = ChatPromptTemplate.from_messages([("system", system_prompt)])
    chain = prompt | llm | StrOutputParser()
    
    response = chain.invoke({
        "student_name": state["student_name"],
        "is_retry": "예" if is_retry else "아니오",
        "concepts": "\n".join(current_lesson.get("concepts", []))
    })
    
    print(f"\n👨‍🏫 선생님: {response}")
    state["messages"].append({"role": "assistant", "content": response})
    
    # 설명을 마친 후, 가상의 학생 응답 대기 (콘솔 입력)
    student_input = input(f"\n👦 {state['student_name']}(학생) 입력: ")
    state["messages"].append({"role": "user", "content": student_input})
    
    return {"messages": state["messages"]}

def assessment_node(state: TutorState):
    print("\n[에이전트] 📝 문제 출제 및 평가 중...")
    chapter_idx = state["current_chapter"]
    current_workbook = state["work_book"][chapter_idx]
    
    problems = current_workbook.get("example_problems", [])
    target_problem = problems[0] if problems else "문제 없음"
    
    print(f"\n👨‍🏫 선생님: 자, 그럼 이 문제를 풀어볼까요?\n[문제] {target_problem}")
    student_answer = input(f"\n👦 {state['student_name']}(학생) 답변: ")
    state["messages"].append({"role": "user", "content": student_answer})
    
    llm = ChatOpenAI(model="gpt-4o", temperature=0).with_structured_output(EvaluationResult)
    
    system_prompt = """초등학교 5학년 수학 선생님으로서 학생({student_name})의 답변을 채점하세요.
    [채점 기준] 풀이 순서와 정답 모두 맞으면 100점, 단순 계산 실수는 70점, 순서 오류는 40점.
    친절한 피드백을 작성하세요."""
    
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("user", "[문제]\n{problem}\n\n[학생 답변]\n{answer}")
    ])
    
    result = chain = prompt | llm
    eval_result = chain.invoke({
        "student_name": state["student_name"],
        "problem": target_problem,
        "answer": student_answer
    })
    
    print(f"\n[평가 결과] {eval_result.score}점 / 오류: {eval_result.error_type}")
    print(f"👨‍🏫 선생님 피드백: {eval_result.feedback}")
    
    state["evaluation"] = eval_result.model_dump()
    state["messages"].append({"role": "assistant", "content": eval_result.feedback})
    
    return {"evaluation": state["evaluation"], "messages": state["messages"]}

def router_node(state: TutorState):
    print("\n[에이전트] 🔀 경로 판별 중...")
    score = state["evaluation"].get("score", 0)
    
    if score >= 80:
        print("▶ 결과: 통과! 다음 단계로 이동합니다.")
        return {"next_step": "end"} # 추후 다음 차시로 넘어가는 로직으로 확장 가능
    else:
        print("▶ 결과: 보충 학습 필요. 설명 노드로 되돌아갑니다.")
        return {"next_step": "retry"}

# ==========================================
# 3. 랭그래프(LangGraph) 조립 및 컴파일
# ==========================================
workflow = StateGraph(TutorState)

# 노드 등록
workflow.add_node("lesson", lesson_node)
workflow.add_node("assess", assessment_node)
workflow.add_node("router", router_node)

# 흐름(Edge) 연결
workflow.set_entry_point("lesson")
workflow.add_edge("lesson", "assess")
workflow.add_edge("assess", "router")

# 라우터의 결과에 따른 분기(Conditional Edge)
workflow.add_conditional_edges(
    "router",
    lambda x: x["next_step"],
    {
        "retry": "lesson",  # 점수가 낮으면 다시 설명으로
        "end": END          # 점수가 높으면 종료 (또는 다음 단원)
    }
)

app = workflow.compile()

# ==========================================
# 4. 실행 테스트
# ==========================================
if __name__ == "__main__":
    # 임시 테스트 데이터 (실제로는 JSON 파일에서 로드)
    sample_lesson = [{"concepts": ["덧셈, 뺄셈, 곱셈, 나눗셈이 섞여 있는 식에서는 곱셈과 나눗셈을 먼저 계산합니다.", "예: $50 - 15 \\times 2$는 곱셈을 먼저 계산해야 해요."]}]
    sample_workbook = [{"example_problems": ["다음 식을 계산 순서에 맞게 풀어보세요. $6 \\times 8 + (13 - 4) \\div 3$"]}]
    
    initial_state: TutorState = {
        "lesson_material": sample_lesson,
        "work_book": sample_workbook,
        "teacher_tips": "학생들이 괄호보다 곱셈을 먼저 하는 실수를 자주 합니다.",
        "current_chapter": 0,
        "student_name": "지민",
        "messages": [],
        "evaluation": {},
        "next_step": ""
    }
    
    print("🚀 AI 수학 튜터 에이전트 시작!")
    # 스트리밍 방식으로 노드 실행 상태 확인
    for output in app.stream(initial_state):
        pass