import streamlit as st
import tiktoken
import pandas as pd
import plotly.express as px
from sklearn.decomposition import PCA
from groq import Groq
import time
from sentence_transformers import SentenceTransformer

# Configuración de la página
st.set_page_config(page_title="Desmontando los LLMs", layout="wide")
st.title("Taller Técnico: Desmontando los LLMs")
st.markdown("**Deep Learning y Arquitecturas Transformer**")

# Configuración de la API de Groq en la barra lateral
st.sidebar.header("Configuración de Groq")
api_key = st.sidebar.text_input("Ingresa tu API Key de Groq Cloud:", type="password")

# Inicializar cliente de Groq si hay llave
client = Groq(api_key=api_key) if api_key else None

st.divider()

# ==========================================
# 3.1. Módulo 1: El Laboratorio del Tokenizador
# ==========================================
st.header("3.1. Módulo 1: El Laboratorio del Tokenizador")
texto_input = st.text_area("Ingresa un texto para tokenizar:", "El procesamiento de lenguaje natural es fascinante.")

if texto_input:
    # Usamos cl100k_base que es estándar para modelos modernos
    enc = tiktoken.get_encoding("cl100k_base")
    tokens = enc.encode(texto_input)
    
    # Mostrar colores alternos (HTML/Markdown)
    st.subheader("Texto dividido en tokens")
    colors = ["#ff9999", "#99ccff", "#99ff99", "#ffcc99", "#d9a5b3"]
    colored_text = ""
    for i, t in enumerate(tokens):
        word = enc.decode([t])
        # Limpiar saltos de línea para la visualización HTML
        word_clean = word.replace('\n', '↵')
        color = colors[i % len(colors)]
        colored_text += f"<span style='background-color:{color}; padding:2px 4px; border-radius:4px; margin:2px;'>{word_clean}</span>"
    st.markdown(colored_text, unsafe_allow_html=True)
    
    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Mapeo a Token IDs")
        df_tokens = pd.DataFrame([{"Token": enc.decode([t]), "Token ID": t} for t in tokens])
        st.dataframe(df_tokens, use_container_width=True)
        
    with col2:
        st.subheader("Métrica Comparativa")
        st.metric(label="Número de Caracteres", value=len(texto_input))
        st.metric(label="Número de Tokens", value=len(tokens))

st.divider()

# ==========================================
# 3.2. Módulo 2: Geometría de las Palabras (Embeddings)
# ==========================================
st.header("3.2. Módulo 2: Geometría de las Palabras (Embeddings)")
st.write("Verificaremos si se cumple la relación geométrica en el espacio latente.")

palabras_input = st.text_input("Ingresa una lista de palabras (separadas por comas):", "king, man, woman, queen, apple, car")
lista_palabras = [p.strip() for p in palabras_input.split(",") if p.strip()]

@st.cache_resource
def load_embedding_model():
    # Usamos un modelo open source ligero para generar los embeddings localmente
    return SentenceTransformer('all-MiniLM-L6-v2')

if st.button("Generar y Graficar Embeddings en 2D"):
    if len(lista_palabras) < 2:
        st.warning("Ingresa al menos 2 palabras para aplicar PCA.")
    else:
        with st.spinner("Generando embeddings y aplicando PCA..."):
            model_emb = load_embedding_model()
            embeddings = model_emb.encode(lista_palabras)
            
            # PCA para reducir a 2D
            n_components = min(2, len(lista_palabras)) # Manejar casos con pocas palabras
            pca = PCA(n_components=n_components)
            emb_2d = pca.fit_transform(embeddings)
            
            # Preparar DataFrame para Plotly
            df_emb = pd.DataFrame({
                "Palabra": lista_palabras, 
                "X": emb_2d[:, 0], 
                "Y": emb_2d[:, 1] if n_components > 1 else [0]*len(lista_palabras)
            })
            
            # Gráfico de dispersión interactivo
            fig = px.scatter(df_emb, x="X", y="Y", text="Palabra", size_max=10, 
                             title="Plano Cartesiano de Embeddings (PCA a 2D)")
            fig.update_traces(textposition='top center', marker=dict(size=12, color='royalblue'))
            st.plotly_chart(fig, use_container_width=True)

st.divider()

# ==========================================
# 3.3. y 3.4. Inferencia, Razonamiento y Métricas (Groq API)
# ==========================================
st.header("3.3. Módulo 3: Inferencia y Razonamiento")

col_p1, col_p2 = st.columns(2)
with col_p1:
    temperature = st.slider("Temperatura (Determinismo vs Creatividad)", min_value=0.0, max_value=2.0, value=0.5, step=0.1)
    st.caption("Valores < 0.3 son deterministas, valores > 0.7 aumentan la aleatoriedad.")
with col_p2:
    top_p = st.slider("Top-P (Nucleus Sampling)", min_value=0.0, max_value=1.0, value=1.0, step=0.05)
    st.caption("Controla la diversidad de la distribución de probabilidad.")

st.subheader("Prompting (Instruction Tuning)")
system_prompt = st.text_area("System Prompt:", "Eres un asistente experto en inteligencia artificial. Responde siempre de forma clara y concisa.")
user_prompt = st.text_area("User Prompt:", "Explica en qué consiste el mecanismo de Self-Attention en la arquitectura Transformer.")

st.header("3.4. Módulo 4: Métricas de Desempeño")

if st.button("Ejecutar Inferencia en Groq"):
    if not api_key:
        st.error("Por favor, ingresa tu API Key de Groq en la barra lateral para continuar.")
    else:
        start_time = time.time()
        with st.spinner("Esperando respuesta de Groq Cloud..."):
            try:
                # Usamos LLaMA 3 8B como modelo low-cost rápido
                chat_completion = client.chat.completions.create(
                    messages=[
                        {"role": "system", "content": system_prompt},
                        {"role": "user", "content": user_prompt}
                    ],
                    model="llama3-8b-8192", 
                    temperature=temperature,
                    top_p=top_p,
                )
                end_time = time.time()
                
                # Extracción de la respuesta
                respuesta = chat_completion.choices[0].message.content
                
                # Extracción de métricas oficiales proporcionadas por Groq
                usage = chat_completion.usage
                prompt_tokens = usage.prompt_tokens
                completion_tokens = usage.completion_tokens
                total_tokens = usage.total_tokens
                
                # Cálculos manuales de desempeño
                total_time_s = end_time - start_time
                throughput = completion_tokens / total_time_s if total_time_s > 0 else 0
                time_per_token = (total_time_s / completion_tokens) * 1000 if completion_tokens > 0 else 0
                
                st.markdown("### Respuesta Generada")
                st.info(respuesta)
                
                st.markdown("### Dashboard de Métricas")
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Time per Token (ms)", f"{time_per_token:.2f}")
                m2.metric("Throughput (tokens/s)", f"{throughput:.2f}")
                m3.metric("Tokens de Entrada (Prompt)", prompt_tokens)
                m4.metric("Tokens de Salida (Completion)", completion_tokens)
                
                st.caption(f"Tiempo total de la petición: {total_time_s:.2f} segundos. Total Tokens procesados: {total_tokens}.")

            except Exception as e:
                st.error(f"Ocurrió un error al conectar con Groq: {e}")
