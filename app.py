from base64 import b64encode
from html import escape
from io import BytesIO

import streamlit as st
from PIL import Image

from features import ROOT, EXAMPLES, STATS, open_image, NoFeatures
from prepare_data import QUERIES
from search import PhotoSearch

st.set_page_config(page_title="Похожие изображения", layout="wide")
PAGE_SIZE = 6


@st.cache_resource(show_spinner="Загрузка…")
def get_search(index_time):
    return PhotoSearch()


@st.cache_data(show_spinner=False)
def preview_css():
    rules = []
    for i, name in enumerate(QUERIES):
        img = open_image(EXAMPLES / name)
        img.thumbnail((180, 180))
        data = BytesIO()
        img.save(data, format="JPEG", quality=90)
        url = b64encode(data.getvalue()).decode("ascii")
        rules.append(f'.st-key-demo{i} button {{background-image:url("data:image/jpeg;base64,{url}")!important}}')
    return "".join(rules)


def change_example(name):
    st.session_state.example = name
    st.session_state.upload_id += 1
    st.session_state.page = 0


def reset_page():
    st.session_state.page = 0


def step_page(delta):
    st.session_state.page += delta


def draw_results(matches, offset):
    with st.container(key="gallery"):
        for rank, item in enumerate(matches[offset:offset + PAGE_SIZE], offset + 1):
            with st.container(key=f"photo{rank}", gap=None):
                st.image(str(item.path), width="stretch")
                score = f"{item.similarity * 100:.1f}".replace(".", ",")
                st.html(f"""
                <div class="info">
                  <span class="filename">{escape(item.path.stem)}</span>
                  <span class="score" title="Сходство с исходным фото">{score} %</span>
                </div>""")


def main():
    state = st.session_state
    state.setdefault("page", 0)
    state.setdefault("upload_id", 0)
    state.setdefault("example", next(iter(QUERIES)))
    style = (ROOT / "style.css").read_text(encoding="utf-8")
    st.html(f"<style>{style}</style>")
    try:
        engine = get_search(STATS.stat().st_mtime_ns)
        st.html(f"<style>{preview_css()}</style>")
    except (OSError, ValueError, KeyError) as error:
        st.error(f"Не удалось открыть базу. {error}")
        st.info("Выполните python prepare_data.py, затем python build.py.")
        st.stop()

    left, right = st.columns([1, 2.65], gap="large")
    with left, st.container(key="query", gap="small"):
        st.html('<h2>Исходное фото</h2>')
        preview = st.empty()
        with st.container(key="uploader", gap=None):
            upload = st.file_uploader("Загрузить фото",
                                      type=["jpg", "jpeg", "png", "webp", "tiff", "tif"],
                                      label_visibility="collapsed", max_upload_size=20,
                                      key=f"upload_{state.upload_id}", on_change=reset_page)
        st.html('<div class="hint">JPG, PNG, WebP или TIFF · до 20 МБ</div>')
        st.html('<div class="sample-label">Примеры</div>')
        with st.container(key="examples", horizontal=True, gap="xsmall"):
            for i, (name, label) in enumerate(QUERIES.items()):
                selected = upload is None and name == state.example
                st.button(label, key=f"demo{i}", help=label, on_click=change_example,
                          args=(name,), type="primary" if selected else "secondary",
                          width="stretch")
        try:
            image = open_image(upload if upload is not None else EXAMPLES / state.example)
            with preview.container(key="origin", gap=None):
                st.image(image, width="stretch")
        except (OSError, ValueError, SyntaxError, Image.DecompressionBombError):
            preview.warning("Не удалось прочитать фото. Проверьте формат и размер до 32 Мп.")
            image = None

    with right:
        with st.container(horizontal=True, vertical_alignment="center", key="controls"):
            st.html('<h2>Похожие изображения</h2>')
            st.html('<div class="count">Количество</div>', width="content")
            k = st.number_input("Количество результатов", min_value=1, max_value=len(engine.paths),
                                value=6, step=1, width=132, label_visibility="collapsed",
                                on_change=reset_page, key="count")
        if image is None:
            st.info("Загрузите другое изображение или выберите один из примеров.")
            return
        try:
            matches, _ = engine.find(image, k)
        except NoFeatures as error:
            st.warning(str(error))
            return
        pages = (k + PAGE_SIZE - 1) // PAGE_SIZE
        state.page = min(state.page, pages - 1)
        draw_results(matches, PAGE_SIZE * state.page)
        if pages > 1:
            with st.container(horizontal=True, horizontal_alignment="center", vertical_alignment="center"):
                st.button("Назад", on_click=step_page, args=(-1,), disabled=state.page == 0)
                st.write(f"{state.page + 1} из {pages}")
                st.button("Далее", on_click=step_page, args=(1,), disabled=state.page == pages - 1)


if __name__ == "__main__":
    main()
