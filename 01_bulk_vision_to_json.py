import os, json, base64, dotenv, time
from io import BytesIO
from pydantic import BaseModel, Field
from langchain_openai import ChatOpenAI
from pdf2image import convert_from_path, pdfinfo_from_path

# 0. 환경 설정 로드
dotenv.load_dotenv()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_DATA_DIR = os.path.join(BASE_DIR, "data", "raw_pdf")
STR_DATA_DIR = os.path.join(BASE_DIR, "data", "structured")

os.makedirs(STR_DATA_DIR, exist_ok=True)

# 1. 데이터 구조 정의
class MathLessonData(BaseModel):
    unit_name: str = Field(description="단원명")
    learning_objective: str = Field(description="학습 목표")
    concepts: list[str] = Field(description="LaTeX 수식을 포함한 개념 설명")
    example_problems: list[str] = Field(description="LaTeX 수식을 포함한 예제 문제 목록")
    teacher_tips: str = Field(description="지도상의 유의점 및 학생들의 빈번한 오류 분석", default="")

# 2. 이미지 변환 함수
def encode_image_from_pdf_page(pdf_path, page_num):
    poppler_path = r"C:/poppler-25.12.0/Library/bin"
    try:
        pages = convert_from_path(
            os.path.abspath(pdf_path), 
            first_page=page_num, 
            last_page=page_num, 
            poppler_path=poppler_path
        )
        if not pages: return None
        buffered = BytesIO()
        pages[0].save(buffered, format="JPEG")
        return base64.b64encode(buffered.getvalue()).decode('utf-8')
    except Exception as e:
        print(f"이미지 변환 오류(Page {page_num}): {e}")
        return None

# 3. 개별 파일 처리 함수
def process_single_file(llm, pdf_filename, output_json_name):
    pdf_path = os.path.join(RAW_DATA_DIR, pdf_filename)
    if not os.path.exists(pdf_path):
        print(f"파일 없음: {pdf_filename}")
        return

    # PDF 전체 페이지 수 확인
    info = pdfinfo_from_path(os.path.abspath(pdf_path), poppler_path=r"C:/poppler-25.12.0/Library/bin")
    total_pages = info["Pages"]
    
    structured_llm = llm.with_structured_output(MathLessonData)
    all_page_results = []

    print(f"\n>>> [{pdf_filename}] 총 {total_pages}페이지 분석 시작")
    
    for p_num in range(1, total_pages + 1):
        print(f"Processing {pdf_filename}: Page {p_num}/{total_pages}...")
        base_image = encode_image_from_pdf_page(pdf_path, p_num)
        if not base_image: continue

        prompt = [
            ("system", "귀하는 초등 수학 교육 전문가입니다. 이미지를 분석하여 단원명, 목표, 개념, 문제, 팁(오류분석)을 구분해 JSON으로 추출하세요. 모든 수식은 LaTeX($...$) 형식을 유지하세요."),
            ("user", [
                {"type": "text", "text": "이 페이지의 내용을 분석해서 구조화해줘."},
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{base_image}"}}
            ])
        ]

        try:
            result = structured_llm.invoke(prompt)
            data = result.model_dump()
            data["page"] = p_num
            all_page_results.append(data)
            time.sleep(1) # API 안정성을 위한 대기
        except Exception as e:
            print(f"에러(Page {p_num}): {e}")

    # 파일 저장
    output_path = os.path.join(STR_DATA_DIR, output_json_name)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(all_page_results, f, indent=4, ensure_ascii=False)
    print(f"✔ 저장 완료: {output_path}")

# 4. 실행 메인
if __name__ == "__main__":
    llm = ChatOpenAI(model="gpt-4o", temperature=0)
    
    # 처리할 파일 리스트 정의 (파일명, 저장할 JSON명)
    tasks = [
        ("5-1_수학_학생용교과서.pdf", "textbook_student.json"),
        ("5-1_수학_문제집.pdf", "workbook.json"),
        ("5-1_수학_교사용교과서.pdf", "textbook_teacher.json"),
        ("5-1_수학_단원지도계획.pdf", "lesson_plan.json")
    ]

    for pdf_file, json_file in tasks:
        process_single_file(llm, pdf_file, json_file)