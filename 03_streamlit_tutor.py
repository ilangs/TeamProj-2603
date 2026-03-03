import streamlit as st
import os, json, dotenv
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# 1. 환경 설정
dotenv.load_dotenv()

# ==========================================
# 2. 데이터 구조 및 초기화 함수
# ==========================================
class EvaluationResult(BaseModel):
    is_correct: bool = Field(description="정답 여부 (True/False)")
    score: int = Field(description="100점 만점 기준 점수")
    feedback: str = Field(description="학생에게 전달할 친절한 피드백")
    error_type: str = Field(description="오류 유형 (없음/계산실수/순서오류 등)", default="없음")

def load_sample_data():
    # 실제 환경에서는 data/structured/ 폴더의 JSON을 읽어옵니다.
    lesson = [{"concepts": ["덧셈, 뺄셈, 곱셈, 나눗셈이 섞여 있는 식에서는 곱셈과 나눗셈을 먼저 계산합니다.", "예: $50 - 15 \\times 2$는 곱셈을 먼저 계산해야 해요."]}]
    workbook = [{"example_problems": ["다음 식을 계산 순서에 맞게 풀어보세요. $6 \\times 8 + (13 - 4) \\div 3$"]}]
    return lesson, workbook

# 스트림릿 세션 상태 초기화
if "messages" not in st.session_state:
    st.session_state.messages = []
    
if "phase" not in st.session_state:
    st.session_state.phase = "lesson" # lesson -> problem -> evaluate -> router

if "tutor_state" not in st.session_state:
    lesson_data, workbook_data = load_sample_data()
    st.session_state.tutor_state = {
        "lesson_material": lesson_data,
        "work_book": workbook_data,
        "current_chapter": 0,
        "student_name": "지민",
        "evaluation": {}
    }

# ==========================================
# 3. 에이전트 핵심 노드 함수 (UI 반응형)
# ==========================================
def run_lesson_node():
    state = st.session_state.tutor_state
    current_lesson = state["lesson_material"][state["current_chapter"]]
    is_retry = len(state["evaluation"]) > 0 and state["evaluation"].get("score", 100) < 80
    
    llm = ChatOpenAI(model="gpt-4o", temperature=0.4)
    prompt = ChatPromptTemplate.from_messages([
        ("system", """당신은 초등학교 5학년 수학 선생님입니다. 학생 이름은 {student_name}입니다.
        아래 [개념]을 친절하게 설명해주세요. 수식은 자연스럽게 읽어주듯 표현하세요.
        마지막엔 "이해했나요?"라고 물어봐주세요.
        재학습 여부: {is_retry} (재학습이라면 이전 실수를 가볍게 격려해주세요)
        [개념]: {concepts}""")
    ])
    
    response = (prompt | llm | StrOutputParser()).invoke({
        "student_name": state["student_name"],
        "is_retry": "예" if is_retry else "아니오",
        "concepts": "\n".join(current_lesson.get("concepts", []))
    })
    
    st.session_state.messages.append({"role": "assistant", "content": response})
    st.session_state.phase = "wait_lesson_response"

def run_problem_node():
    state = st.session_state.tutor_state
    current_workbook = state["work_book"][state["current_chapter"]]
    problem = current_workbook.get("example_problems", ["문제 없음"])[0]
    
    msg = f"자, 그럼 이 문제를 풀어볼까요?\n\n**[문제]** {problem}"
    st.session_state.messages.append({"role": "assistant", "content": msg})
    st.session_state.phase = "wait_answer"

def run_evaluation_node(user_answer):
    state = st.session_state.tutor_state
    current_workbook = state["work_book"][state["current_chapter"]]
    problem = current_workbook.get("example_problems", ["문제 없음"])[0]
    
    llm = ChatOpenAI(model="gpt-4o", temperature=0).with_structured_output(EvaluationResult)
    prompt = ChatPromptTemplate.from_messages([
        ("system", """초등학교 5학년 수학 선생님으로서 학생({student_name})의 답변을 채점하세요.
        풀이 순서와 정답 모두 맞으면 100점, 단순 계산 실수는 70점, 순서 오류는 40점.
        다정하게 피드백을 작성하세요."""),
        ("user", "[문제]\n{problem}\n\n[학생 답변]\n{answer}")
    ])
    
    eval_result = (prompt | llm).invoke({
        "student_name": state["student_name"],
        "problem": problem,
        "answer": user_answer
    })
    
    state["evaluation"] = eval_result.model_dump()
    st.session_state.messages.append({"role": "assistant", "content": eval_result.feedback})
    
    # 라우터 로직
    if eval_result.score >= 80:
        st.session_state.messages.append({"role": "assistant", "content": "🎉 훌륭해요! 완벽하게 통과했습니다. 다음 단원으로 넘어갈 준비가 되었네요!"})
        st.session_state.phase = "end"
    else:
        st.session_state.messages.append({"role": "assistant", "content": "💡 아쉽지만 아직 헷갈리는 부분이 있는 것 같아요. 선생님이랑 다시 한번 살펴볼까요?"})
        st.session_state.phase = "lesson" # 오답 시 다시 설명으로 순환

# ==========================================
# 4. 스트림릿 UI 레이아웃
# ==========================================
st.set_page_config(page_title="AI 수학 선생님", page_icon="👨‍🏫")
st.title("👨‍🏫 초등 5학년 1:1 맞춤 수학 튜터")

# 사이드바 (디버깅 및 상태 확인용)
with st.sidebar:
    st.header("에이전트 상태 모니터링")
    st.write(f"**현재 페이즈:** `{st.session_state.phase}`")
    if st.session_state.tutor_state.get("evaluation"):
        st.write("**마지막 평가 점수:**", st.session_state.tutor_state["evaluation"].get("score"))
        st.write("**분석된 오류:**", st.session_state.tutor_state["evaluation"].get("error_type"))

# 초기 설명 시작
if len(st.session_state.messages) == 0 and st.session_state.phase == "lesson":
    with st.spinner("선생님이 수업을 준비 중입니다..."):
        run_lesson_node()

# 채팅 히스토리 렌더링
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# 사용자 입력 처리
if prompt := st.chat_input("메시지를 입력하세요..."):
    # 1. 사용자 화면에 입력값 표시
    with st.chat_message("user"):
        st.markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})
    
    # 2. 페이즈에 따른 에이전트 행동 분기
    if st.session_state.phase == "wait_lesson_response":
        # 학생이 설명을 듣고 대답하면, 바로 문제를 출제합니다.
        with st.chat_message("assistant"):
            with st.spinner("문제를 가져오는 중..."):
                run_problem_node()
                st.rerun() # 화면 갱신
                
    elif st.session_state.phase == "wait_answer":
        # 학생이 문제에 대한 답을 입력하면, 평가를 진행합니다.
        with st.chat_message("assistant"):
            with st.spinner("선생님이 채점 중입니다..."):
                run_evaluation_node(prompt)
                
                # 라우터 결과에 따라 다시 개념 설명을 해야 한다면 즉시 실행
                if st.session_state.phase == "lesson":
                    run_lesson_node()
                    
                st.rerun() # 화면 갱신