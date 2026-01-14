import os
import re
import requests
import pandas as pd
import numpy as np
import faiss
import streamlit as st
from sentence_transformers import SentenceTransformer
import google.generativeai as genai
import time

# --- 0. 페이지 설정 및 API 키 로드 ---
st.set_page_config(
    page_title="초등 5학년 2학기 도서 추천 시스템",
    page_icon="📚",
    layout="wide",
)

# Streamlit Secrets를 사용하여 API 키를 안전하게 로드합니다.
try:
    ALADIN_API_KEY = st.secrets["ALADIN_API_KEY"]
    GEMINI_API_KEY = st.secrets["GEMINI_API_KEY"]
    genai.configure(api_key=GEMINI_API_KEY)
except (KeyError, FileNotFoundError):
    st.error("🚨 API 키가 설정되지 않았습니다.")
    st.info("프로젝트 폴더의 `.streamlit/secrets.toml` 파일을 생성하고 키를 입력하세요.")
    st.stop()

# --- 1. 데이터 전처리 및 모델 로딩 (캐시 활용) ---

@st.cache_data
def preprocess_korean_history_curriculum():
    korean_history_data = [
        {
            "standard_id": "[6사04-01]", "grade_level": "5~6학년",
            "standard_text": "선사 시대와 고조선의 유적과 유물을 활용하여 당시 사람들의 생활을 추론한다.",
            "historical_period": "선사 시대, 고조선", "core_concepts": "유적, 유물, 생활 모습, 추론",
            "process_skills": "활용하기, 추론하기, 탐구 과정 경험",
            "explanation": "선사 시대와 고조선의 유적과 유물을 활용하여 당시 사람들의 생활 모습을 추론하는 탐구 과정을 경험하도록 설정함.",
            "pedagogical_notes": "유적과 유물을 활용한 탐구 과정을 경험하며 당시 사회 모습과 생활을 파악하는 데 중점을 둔다. 역사적 관점에 따라 당시 모습을 다르게 해석할 수 있음을 파악하도록 지도한다."
        },
        {
            "standard_id": "[6사04-02]", "grade_level": "5~6학년",
            "standard_text": "역사 기록이나 유적과 유물에 나타난 고대 사람들의 생각과 생활을 추론한다.",
            "historical_period": "고대 (삼국, 가야, 통일신라, 발해)", "core_concepts": "역사 기록, 삼국사기, 삼국유사, 생각과 생활",
            "process_skills": "추론하기, 탐구하기, 알아보기",
            "explanation": "고대의 역사 기록이나 유적과 유물을 활용하여 당시 사람들의 생각이나 생활 모습을 추론하기 위해 설정한 것이다.",
            "pedagogical_notes": "학생들이 역사 지식에 대해 질문을 하고 답을 찾아가는 과정을 경험하도록 학습 주제에 따라 적절한 역사 탐구 방법을 안내한다."
        },
        {
            "standard_id": "[6사04-03]", "grade_level": "5~6학년",
            "standard_text": "다양한 역사 자료를 활용하여 고려 시대 사회 모습과 사람들의 생활을 추론한다.",
            "historical_period": "고려 시대", "core_concepts": "고려, 종교, 성별, 신분, 교류",
            "process_skills": "자료 활용하기, 추론하기, 탐구하기",
            "explanation": "유적과 유물, 역사 기록 등 여러 자료를 활용하여 고려 시대 사회 모습과 사람들의 생활을 탐구하도록 설정한 것이다.",
            "pedagogical_notes": "종교, 성별, 신분, 교류 등과 관련 있는 자료를 탐구하며 당시 사회 모습과 사람들의 생활을 시대적 맥락에 맞게 파악하는지 평가한다."
        },
        {
            "standard_id": "[6사05-01]", "grade_level": "5~6학년",
            "standard_text": "조선 시대 사람들의 생각과 생활에 유교 문화가 미친 영향을 파악한다.",
            "historical_period": "조선 시대", "core_concepts": "조선, 유교 문화, 생각과 생활",
            "process_skills": "영향 파악하기, 탐구하기",
            "explanation": "유교 문화가 정착되는 과정에서 조선 시대 사람들의 생각과 생활이 어떻게 달라졌는지를 여러 분야에서 파악하도록 설정한 것이다.",
            "pedagogical_notes": "조선 전기부터 조선 후기까지 유교 문화가 조선 사회에 미친 영향을 파악하는 데 중점을 둔다."
        },
        {
            "standard_id": "[6사05-02]", "grade_level": "5~6학년",
            "standard_text": "조선 후기 사회·문화적 변화와 개항기 근대 문물 수용 과정에서 달라진 사람들의 생활을 이해한다.",
            "historical_period": "조선 후기, 개항기", "core_concepts": "조선 후기, 사회·문화적 변화, 개항기, 근대 문물 수용",
            "process_skills": "이해하기, 파악하기",
            "explanation": "조선 후기 사회·문화적 변화 양상과 개항 이후 근대 문물 수용으로 달라진 생활 모습을 이해하도록 설정한 것이다.",
            "pedagogical_notes": "조선 후기 사회·문화적 변화와 근대 문물의 수용 과정에서 사람들의 생각과 생활이 변화되었음을 다양한 자료를 통해 파악한다."
        },
        {
            "standard_id": "[6사06-01]", "grade_level": "5~6학년",
            "standard_text": "일제의 식민 통치와 이에 대한 저항이 사회와 생활에 미친 영향을 이해한다.",
            "historical_period": "일제 강점기", "core_concepts": "식민 통치, 저항, 3·1 운동, 국권 회복",
            "process_skills": "영향 이해하기, 알아보기, 살펴보기",
            "explanation": "일제 식민 통치와 국권 회복을 위한 저항으로 달라진 사회와 식민 통치하에 사람들의 생활 모습을 알아보도록 설정한 것이다.",
            "pedagogical_notes": "구체적인 사례로 당시 사회와 사람들의 생활을 깊이 있게 탐구하는 데 중점을 둔다."
        },
        {
            "standard_id": "[6사06-02]", "grade_level": "5~6학년",
            "standard_text": "8·15 광복과 6·25 전쟁이 사회와 생활에 미친 영향을 파악한다.",
            "historical_period": "현대 (광복, 6·25 전쟁)", "core_concepts": "광복, 6·25 전쟁, 사회 변화, 생활 영향",
            "process_skills": "영향 파악하기, 이해하기",
            "explanation": "8·15 광복과 6·25 전쟁이 사회와 사람들의 생활에 가져온 변화를 살펴보도록 설정한 것이다.",
            "pedagogical_notes": "8·15 광복부터 6·25 전쟁에 이르는 역사 사건들을 연대기 순서대로 나열하여 다루기보다 광복과 전쟁이 당시 사회와 생활에 미친 영향을 탐색하는 데 중점을 둔다."
        }
    ]
    df = pd.DataFrame(korean_history_data)
    df['full_context_doc'] = (
        "성취기준 ID: " + df['standard_id'] + " | 학년: " + df['grade_level'] + " | 시대: " + df['historical_period'] +
        " | 핵심 개념: " + df['core_concepts'] + " | 주요 활동: " + df['process_skills'] + " | 성취기준: " + df['standard_text'] +
        " | 해설: " + df['explanation'] + " | 수업 적용 시 고려사항: " + df['pedagogical_notes']
    )
    return df

@st.cache_resource
def load_embedding_model():
    return SentenceTransformer('jhgan/ko-sroberta-multitask')

@st.cache_data
def build_vector_index(_df):
    model = load_embedding_model()
    corpus = _df['full_context_doc'].tolist()
    embeddings = model.encode(corpus)
    faiss.normalize_L2(embeddings)
    index = faiss.IndexFlatIP(embeddings.shape[1])
    index.add(embeddings.astype('float32'))
    return index

# --- 2. RAG 파이프라인 함수 ---

def retrieve_context(query, model, index, df, top_k=1):
    query_vector = model.encode([query])
    faiss.normalize_L2(query_vector)
    _, indices = index.search(query_vector.astype('float32'), top_k)
    if indices.size == 0:
        return pd.DataFrame()
    best_indices = indices.flatten()
    return df.iloc[best_indices]

def call_gemini_with_retry(model, prompt, max_retries=3):
    delay = 2
    for attempt in range(max_retries):
        try:
            return model.generate_content(prompt)
        except Exception as e:
            error_msg = str(e)
            if "429" in error_msg or "Quota" in error_msg or "ResourceExhausted" in error_msg:
                if attempt < max_retries - 1:
                    wait_time = delay * (2 ** attempt)
                    st.toast(f"⚠️ 트래픽이 많아 {wait_time}초 후 재시도합니다... ({attempt+1}/{max_retries})", icon="⏳")
                    time.sleep(wait_time)
                    continue
            st.error(f"🚨 Gemini API 오류 발생: {error_msg}")
            return None
    return None

def generate_search_keywords(user_query, retrieved_doc):
    if retrieved_doc.empty:
        return None
        
    try:
        # [수정됨] gemini-1.5-flash (404 오류) -> gemini-2.5-flash (최신 모델)
        model_gen = genai.GenerativeModel('gemini-2.5-flash')
        context = retrieved_doc['full_context_doc'].iloc[0]
        prompt = f"""
        당신은 초등 한국사 교육 전문가입니다. 교사의 질문과 관련 교육과정 내용을 바탕으로, 초등학생용 한국사 도서를 찾기 위한 검색 키워드 목록을 생성해주세요.

        [교사의 질문]
        {user_query}

        [관련 교육과정 내용]
        {context}

        [지침]
        - 키워드는 쉼표(,)로 구분된 하나의 문자열로 반환해주세요.
        - 역사적 인물, 사건, 시대, 문화, 유물 등 도서 검색에 실질적으로 도움이 될 핵심 단어를 5개에서 7개 사이로 생성해주세요.
        - 키워드는 명사 형태로 간결하게 제시해주세요.

        [예시]
        유관순, 3.1 운동, 독립운동가, 일제강점기, 대한민국 임시정부, 안중근

        [생성할 검색 키워드 목록]
        """
        response = call_gemini_with_retry(model_gen, prompt)
        if response:
            return response.text.strip()
        return None
    except Exception as e:
        st.error(f"🚨 키워드 생성 중 예기치 못한 오류: {e}")
        return None

def search_books_aladin(keywords_str):
    if not keywords_str:
        return []
    
    book_list = []
    isbn_set = set()
    keywords = [k.strip() for k in keywords_str.split(',') if k.strip()]
    
    progress_bar = st.progress(0)
    
    for i, keyword in enumerate(keywords):
        try:
            url = "http://www.aladin.co.kr/ttb/api/ItemSearch.aspx"
            params = {
                'ttbkey': ALADIN_API_KEY, 'Query': keyword, 'QueryType': 'Keyword',
                'MaxResults': 10, 'start': 1, 'SearchTarget': 'Book',
                'output': 'js', 'Version': '20131101', 'OptResult': 'card',
                'CategoryId': 1108
            }
            response = requests.get(url, params=params)
            time.sleep(0.5) 
            response.raise_for_status()
            data = response.json()

            if 'item' in data:
                for item in data['item']:
                    pub_date_str = item.get('pubDate', '')
                    if pub_date_str:
                        try:
                            pub_year = int(pub_date_str.split('-')[0])
                            if pub_year >= 2015:
                                isbn = item.get('isbn13')
                                if isbn and isbn not in isbn_set:
                                    book_list.append({
                                        'title': item.get('title', '제목 없음'),
                                        'author': item.get('author', '저자 정보 없음'),
                                        'description': item.get('description', ''),
                                        'link': item.get('link', '#'),
                                        'cover': item.get('cover', ''),
                                        'isbn13': isbn,
                                        'pages': item.get('itemPage', 0),
                                        'pubDate': pub_date_str
                                    })
                                    isbn_set.add(isbn)
                        except (ValueError, IndexError):
                            pass
        except Exception:
            pass
        progress_bar.progress((i + 1) / len(keywords))
    
    progress_bar.empty()
    return book_list

def get_final_recommendation(user_query, retrieved_doc, book_list):
    if retrieved_doc.empty or not book_list:
        return None

    try:
        # [수정됨] gemini-1.5-flash (404 오류) -> gemini-2.5-flash (최신 모델)
        model_gen = genai.GenerativeModel('gemini-2.5-flash')
        context = retrieved_doc['full_context_doc'].iloc[0]
        book_context = "\n".join([f"- 제목: {b['title']}, 저자: {b['author']}, 설명: {b['description'][:80]}..." for b in book_list[:25]])

        prompt = f"""
        당신은 초등 한국사 교육 전문가입니다. 교사의 질문과 관련 교육과정 내용을 바탕으로, 아래 후보 도서 목록에서 가장 적합한 책 10권을 골라 추천해주세요.
        각 추천은 반드시 아래에 명시된 지정된 형식으로 정확하게 구분하여 작성해야 합니다.

        [교사의 질문]
        {user_query}

        [관련 교육과정 내용]
        {context}

        [후보 도서 목록]
        {book_context}
        ---
        [출력 형식]
        각 추천은 다음 형식을 엄격하게 따라야 합니다.

        [추천1]
        **📚 추천 도서:** [책 제목]
        **💡 추천 이유:** [이 책이 교사의 질문과 교육과정에 어떻게 부합하는지, 초등학생 눈높이에서 어떤 점이 좋은지 구체적으로 서술]

        ... (반복)
        """
        response = call_gemini_with_retry(model_gen, prompt)
        if response:
            return response.text
        return None
    except Exception as e:
        st.error(f"🚨 최종 추천 생성 중 오류: {e}")
        return None

# --- 3. UI 구성 ---
def main():
    st.title("📚 초등 5학년 2학기 교육과정 연계 도서 추천")
    st.write("한국사 수업에 활용할 도서를 찾아드립니다. (2015년 이후 출판된 도서 대상)")

    with st.form("search_form"):
        search_keyword = st.text_input("수업 주제나 궁금한 내용을 입력하세요:", placeholder="예: 일제강점기 독립운동, 고조선 사람들의 생활, 6.25 전쟁의 영향")
        submit_button = st.form_submit_button("AI 추천 받기")

    if submit_button and search_keyword:
        with st.spinner("AI 교육 전문가가 교육과정을 분석하고 알맞은 도서를 찾고 있습니다... 🧑‍🏫"):
            retrieved_document = retrieve_context(search_keyword, embedding_model, faiss_index, df_curriculum)
            
            if retrieved_document.empty:
                st.warning("관련된 교육과정을 찾지 못했습니다.")
                st.stop()
            
            st.subheader("📝 AI가 참고한 관련 교육과정", divider='blue')
            st.caption(f"성취기준 ID: {retrieved_document['standard_id'].iloc[0]}")
            st.info(f"**{retrieved_document['standard_text'].iloc[0]}**")

            generated_keywords = generate_search_keywords(search_keyword, retrieved_document)
            
            if generated_keywords:
                with st.expander("🔍 AI가 생성한 도서 검색 키워드 보기"):
                    st.write(generated_keywords)

                candidate_books = search_books_aladin(generated_keywords)

                if not candidate_books:
                    st.error("아쉽지만 조건에 맞는 도서를 찾지 못했습니다.")
                else:
                    final_recommendation = get_final_recommendation(search_keyword, retrieved_document, candidate_books)
                    
                    if final_recommendation:
                        st.subheader(f"'{search_keyword}' 관련 추천 도서", divider='rainbow')
                        
                        recommendations = re.split(r'\[추천\d+\]', final_recommendation)
                        
                        for rec_text in recommendations:
                            rec_text = rec_text.strip()
                            if rec_text:
                                title_match = re.search(r"\*\*📚 추천 도서:\*\*\s*(.*)", rec_text)
                                if title_match:
                                    title = title_match.group(1).strip()
                                    book_info = next((book for book in candidate_books if title.replace(" ", "") in book['title'].replace(" ", "") or book['title'].replace(" ", "") in title.replace(" ", "")), None)
                                    
                                    if book_info:
                                        col1, col2 = st.columns([1, 3])
                                        with col1:
                                            if book_info['cover']:
                                                st.image(book_info['cover'], use_container_width=True)
                                            else:
                                                st.caption("표지 없음")
                                        with col2:
                                            st.markdown(f"**📚 {book_info['title']}**")
                                            reason_match = re.search(r"\*\*💡 추천 이유:\*\*(.*)", rec_text, re.DOTALL)
                                            if reason_match:
                                                st.write(reason_match.group(1).strip())
                                            
                                            st.caption(f"저자: {book_info['author']} | {book_info['pubDate']}")
                                            st.link_button("알라딘에서 보기", book_info['link'])
                                        st.divider()
                                    else:
                                        st.markdown(rec_text)
                                        st.divider()

if __name__ == "__main__":
    df_curriculum = preprocess_korean_history_curriculum()
    embedding_model = load_embedding_model()
    faiss_index = build_vector_index(df_curriculum)
    main()