import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(
    page_title="Course Recommendation System",
    page_icon="🎓",
    layout="wide"
)

# Course catalogue from the original notebook
courses = [
    {
        "title": "Programming with Python",
        "category": "Core Programming",
        "description": "Write scripts, work with lists, dictionaries, functions, file handling and modular code in Python."
    },
    {
        "title": "Data Analytics and Dashboards",
        "category": "Data & BI",
        "description": "Clean messy datasets, summarize metrics, build visual charts and explore patterns in data."
    },
    {
        "title": "Machine Learning Foundations",
        "category": "AI & ML",
        "description": "Train classification and regression models, split datasets, tune features and measure model accuracy."
    },
    {
        "title": "Web Interface Development",
        "category": "Frontend Web",
        "description": "Create structured web pages using HTML, style layouts with CSS and add interactivity with JavaScript."
    },
    {
        "title": "SQL and Database Design",
        "category": "Databases",
        "description": "Design relational tables, write SQL queries, use joins and manage structured records safely."
    },
    {
        "title": "Network and Web Security",
        "category": "Cybersecurity",
        "description": "Learn threat basics, authentication, encryption, secure coding practices and protecting digital systems."
    },
    {
        "title": "Data Structures and C++",
        "category": "Problem Solving",
        "description": "Implement arrays, stacks, queues, trees, searching, sorting and algorithmic logic in C++."
    },
    {
        "title": "Graphic Design and Reel Editing",
        "category": "Digital Media",
        "description": "Make visual posters, edit photos, cut short videos and combine sound with clean transitions."
    },
    {
        "title": "Cloud Hosting and Automation",
        "category": "Cloud & DevOps",
        "description": "Deploy applications on cloud servers, manage containers and streamline build workflows."
    },
    {
        "title": "Accounting and Financial Basics",
        "category": "Commerce & Finance",
        "description": "Understand ledgers, balance sheets, expense tracking, budgeting and financial statements."
    }
]

# Convert course details into searchable text and create TF-IDF vectors
corpus = [
    f"{course['title']} {course['category']} {course['description']}"
    for course in courses
]

vectorizer = TfidfVectorizer(stop_words="english")
course_vectors = vectorizer.fit_transform(corpus)


def recommend_courses(query, top_n=3):
    query_vector = vectorizer.transform([query])
    scores = cosine_similarity(query_vector, course_vectors).flatten()
    top_indices = scores.argsort()[::-1][:top_n]
    return [(courses[index], scores[index]) for index in top_indices]


# Streamlit interface
st.title("🎓 Course Recommendation System")
st.write(
    "Describe what you want to learn. The app uses **TF-IDF** and "
    "**cosine similarity** to recommend the most relevant courses."
)

st.subheader("Find courses for your interests")

query = st.text_area(
    "Enter your learning interests:",
    value="I want to learn Python, data analysis and machine learning.",
    height=100,
    placeholder="Example: Build websites with HTML, CSS and JavaScript"
)

top_n = st.slider("Number of recommendations", min_value=1, max_value=10, value=3)

if st.button("Recommend Courses", type="primary"):
    if not query.strip():
        st.warning("Please enter your learning interests.")
    else:
        recommendations = recommend_courses(query, top_n)

        if not recommendations or all(score == 0 for _, score in recommendations):
            st.warning(
                "No close match was found. Try using terms related to the course "
                "titles, categories, or descriptions."
            )
        else:
            st.subheader("Recommended Courses")
            for rank, (course, score) in enumerate(recommendations, start=1):
                with st.container(border=True):
                    st.markdown(f"### {rank}. {course['title']}")
                    st.write(f"**Category:** {course['category']}")
                    st.write(course["description"])
                    st.write(f"**Similarity Score:** {score:.4f}")
                    st.progress(float(score))

with st.expander("View all available courses"):
    for course in courses:
        st.markdown(f"**{course['title']}** — {course['category']}")
        st.write(course["description"])

st.caption("Recommendation method: TF-IDF Vectorization + Cosine Similarity")
