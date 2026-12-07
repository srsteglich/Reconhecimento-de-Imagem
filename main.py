import sqlite3
import threading
import time
from datetime import datetime
from pathlib import Path

import av
import cv2
import numpy as np
import streamlit as st
from insightface.app import FaceAnalysis
from streamlit_webrtc import RTCConfiguration, WebRtcMode, webrtc_streamer

# CONFIGURACOES
BASE_DIR = Path(__file__).resolve().parent
DB_PATH = BASE_DIR / "reconhecimento.db"
LIMIAR_SIMILARIDADE = 0.45
LIMIAR_PROVA_VIDA = 0.80
PROCESSAR_A_CADA_N_FRAMES = 3
INTERVALO_LOG_SEGUNDOS = 10

# Para uso local, STUN normalmente e suficiente.
RTC_CONFIGURATION = RTCConfiguration(
    {"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]}
)
DB_LOCK = threading.Lock()
MODEL_LOCK = threading.Lock()

# SQLITE
def conectar():
    conn = sqlite3.connect(DB_PATH, timeout=20)
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA busy_timeout = 20000")
    return conn

def inicializar_banco():
    with DB_LOCK, conectar() as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS pessoas (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                nome TEXT NOT NULL,
                embedding BLOB NOT NULL,
                criado_em TEXT NOT NULL
            )
            """
        )
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS reconhecimentos (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                pessoa_id INTEGER,
                resultado TEXT NOT NULL,
                similaridade REAL,
                pontuacao_vida REAL,
                detalhe TEXT,
                criado_em TEXT NOT NULL,
                FOREIGN KEY (pessoa_id) REFERENCES pessoas(id)
                    ON DELETE SET NULL
            )
            """
        )

def registrar_evento(
    pessoa_id,
    resultado,
    similaridade=None,
    pontuacao_vida=None,
    detalhe=None,
):
    agora = datetime.now().isoformat(timespec="seconds")
    with DB_LOCK, conectar() as conn:
        conn.execute(
            """
            INSERT INTO reconhecimentos
            (pessoa_id, resultado, similaridade, pontuacao_vida,
             detalhe, criado_em)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                pessoa_id,
                resultado,
                similaridade,
                pontuacao_vida,
                detalhe,
                agora,
            ),
        )

def listar_pessoas_com_embedding():
    with DB_LOCK, conectar() as conn:
        linhas = conn.execute(
            "SELECT id, nome, embedding FROM pessoas ORDER BY nome"
        ).fetchall()

    pessoas = []
    for pessoa_id, nome, dados in linhas:
        embedding = np.frombuffer(dados, dtype=np.float32).copy()
        norma = np.linalg.norm(embedding)
        if norma > 0 and np.isfinite(norma):
            pessoas.append((pessoa_id, nome, embedding / norma))
    return pessoas

def cadastrar_pessoa(nome, embedding):
    nome = nome.strip()
    if not nome:
        raise ValueError("Informe o nome da pessoa.")

    agora = datetime.now().isoformat(timespec="seconds")
    dados = embedding.astype(np.float32).tobytes()
    with DB_LOCK, conectar() as conn:
        cursor = conn.execute(
            """
            INSERT INTO pessoas (nome, embedding, criado_em)
            VALUES (?, ?, ?)
            """,
            (nome, dados, agora),
        )
        return cursor.lastrowid

def excluir_pessoa(pessoa_id):
    with DB_LOCK, conectar() as conn:
        conn.execute("DELETE FROM pessoas WHERE id = ?", (pessoa_id,))

# MODELO FACIAL 
@st.cache_resource
def carregar_modelo():
    # Mantem a configuracao de prova de vida usada no programa original.
    # Se a sua versao do InsightFace nao aceitar addons/liveness_mode,
    # consulte a observacao mostrada na interface.
    modelo = FaceAnalysis(
        name="buffalo_l",
        providers=["CPUExecutionProvider"],
        addons=["liveness"],
        liveness_mode="normal",
        liveness_threshold=LIMIAR_PROVA_VIDA,
    )
    modelo.prepare(ctx_id=-1, det_size=(640, 640))
    return modelo

def normalizar_embedding(rosto):
    original = getattr(rosto, "embedding", None)
    if original is None:
        raise ValueError("O modelo não forneceu características faciais.")

    embedding = np.asarray(original, dtype=np.float32)
    norma = np.linalg.norm(embedding)
    if norma == 0 or not np.isfinite(norma):
        raise ValueError("O vetor facial e inválido.")
    return embedding / norma

def analisar_cadastro(imagem, modelo):
    with MODEL_LOCK:
        rostos = modelo.get(imagem)

    if len(rostos) == 0:
        raise ValueError("Nenhum rosto foi detectado.")
    if len(rostos) != 1:
        raise ValueError("O cadastro deve conter exatamente um rosto.")

    rosto = rostos[0]
    prova = getattr(rosto, "liveness", None)
    if prova is None:
        raise ValueError("O modelo não retornou a prova de vida.")

    status = getattr(prova, "status", None)
    esta_vivo = getattr(prova, "is_live", None)
    pontuacao = getattr(prova, "live_score", None)

    if status == "input_rejected":
        motivo = getattr(prova, "reason", None)
        raise ValueError(
            "Captura rejeitada pela prova de vida. "
            + (motivo or "Afaste-se um pouco e tente novamente.")
        )
    if status != "ok" or esta_vivo is not True:
        raise ValueError("A prova de vida não foi aprovada.")
    if pontuacao is None:
        raise ValueError("A prova de vida não retornou pontuação.")

    return normalizar_embedding(rosto), float(pontuacao)

def ler_imagem(foto):
    if foto is None:
        raise ValueError("Capture uma imagem pela webcam.")
    dados = np.frombuffer(foto.getvalue(), dtype=np.uint8)
    imagem = cv2.imdecode(dados, cv2.IMREAD_COLOR)
    if imagem is None:
        raise ValueError("Não foi possível ler a imagem.")
    return imagem

# COMPARACAO FACIAL 
def buscar_pessoa(embedding, pessoas):
    melhor_id = None
    melhor_nome = None
    melhor_similaridade = -1.0

    for pessoa_id, nome, cadastrado in pessoas:
        if cadastrado.shape != embedding.shape:
            continue
        similaridade = float(np.dot(embedding, cadastrado))
        if similaridade > melhor_similaridade:
            melhor_id = pessoa_id
            melhor_nome = nome
            melhor_similaridade = similaridade

    if melhor_id is not None and melhor_similaridade >= LIMIAR_SIMILARIDADE:
        return melhor_id, melhor_nome, melhor_similaridade
    return None, "NÃO CADASTRADO", melhor_similaridade

# PROCESSAMENTO DO VIDEO EM MOVIMENTO
class ProcessadorFacial:
    def __init__(self, modelo, pessoas):
        self.modelo = modelo
        self.pessoas = pessoas
        self.contador_frames = 0
        self.ultimos_resultados = []
        self.ultimo_log = {}

    def _pode_registrar(self, chave):
        agora = time.monotonic()
        anterior = self.ultimo_log.get(chave, 0)
        if agora - anterior >= INTERVALO_LOG_SEGUNDOS:
            self.ultimo_log[chave] = agora
            return True
        return False

    def _reconhecer(self, imagem):
        with MODEL_LOCK:
            rostos = self.modelo.get(imagem)

        resultados = []
        for rosto in rostos:
            bbox = np.asarray(rosto.bbox, dtype=int)
            x1, y1, x2, y2 = bbox.tolist()

            try:
                embedding = normalizar_embedding(rosto)
                pessoa_id, nome, similaridade = buscar_pessoa(
                    embedding, self.pessoas
                )
            except Exception:
                pessoa_id = None
                nome = "Sem Cadastro"
                similaridade = -1.0

            conhecido = pessoa_id is not None
            resultados.append(
                {
                    "bbox": (x1, y1, x2, y2),
                    "pessoa_id": pessoa_id,
                    "nome": nome,
                    "similaridade": similaridade,
                    "conhecido": conhecido,
                }
            )

            chave = pessoa_id if conhecido else "desconhecido"
            if self._pode_registrar(chave):
                registrar_evento(
                    pessoa_id=pessoa_id,
                    resultado="RECONHECIDO" if conhecido else "NÃO_IDENTIFICADO",
                    similaridade=(
                        similaridade if np.isfinite(similaridade) else None
                    ),
                    detalhe="Reconhecimento em vídeo ao vivo",
                )

        return resultados

    @staticmethod
    def _desenhar(imagem, resultados):
        altura, largura = imagem.shape[:2]
        for item in resultados:
            x1, y1, x2, y2 = item["bbox"]
            x1 = max(0, min(x1, largura - 1))
            y1 = max(0, min(y1, altura - 1))
            x2 = max(0, min(x2, largura - 1))
            y2 = max(0, min(y2, altura - 1))

            # Verde para cadastrado; vermelho para desconhecido.
            cor = (0, 200, 0) if item["conhecido"] else (0, 0, 255)
            nome = item["nome"]
            similaridade = item["similaridade"]
            if np.isfinite(similaridade):
                texto = f"{nome}  {similaridade:.2f}"
            else:
                texto = nome

            cv2.rectangle(imagem, (x1, y1), (x2, y2), cor, 3)

            (tw, th), _ = cv2.getTextSize(
                texto, cv2.FONT_HERSHEY_SIMPLEX, 0.65, 2
            )
            topo = max(0, y1 - th - 14)
            cv2.rectangle(imagem, (x1, topo), (x1 + tw + 10, y1), cor, -1)
            cv2.putText(
                imagem,
                texto,
                (x1 + 5, y1 - 7),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )
        return imagem

    def recv(self, frame):
        imagem = frame.to_ndarray(format="bgr24")
        self.contador_frames += 1

        if self.contador_frames % PROCESSAR_A_CADA_N_FRAMES == 0:
            self.ultimos_resultados = self._reconhecer(imagem)

        imagem = self._desenhar(imagem, self.ultimos_resultados)
        return av.VideoFrame.from_ndarray(imagem, format="bgr24")

# INTERFACE STREAMLIT
st.set_page_config(
    page_title="Reconhecimento Facial em Movimento",
    page_icon="👤",
    layout="wide",
)
inicializar_banco()

st.title("Reconhecimento Facial em Movimento")
# st.caption("Python + Streamlit + SQLite + InsightFace + WebRTC")
st.info(
    "Verde: pessoa cadastrada. Vermelho: pessoa não cadastrada. "
    "\n\n Use este projeto somente com consentimento e proteja o banco,"
    "pois incorporações faciais são dados biométricos."
)

try:
    modelo = carregar_modelo()
except Exception as erro:
    st.error("Não foi possível carregar a biblioteca e a prova de vida.")
    st.write(
        "A configuração addons=['liveness'] veio do programa original. "
        "Ela exige uma distribuicao da biblioteca que ofereca esse complemento."
    )
    st.exception(erro)
    st.stop()

aba_cadastro, aba_tempo_real, aba_consulta = st.tabs(
    ["Cadastrar", "Reconhecimento ao vivo", "Pessoas e histórico"]
)

with aba_cadastro:
    st.subheader("Cadastrar pessoa")
    nome = st.text_input("Nome da pessoa", key="nome_cadastro")
    foto = st.camera_input("Tirar foto para cadastro", key="foto_cadastro")

    if st.button("Validar e cadastrar", type="primary"):
        try:
            imagem = ler_imagem(foto)
            embedding, pontuacao_vida = analisar_cadastro(imagem, modelo)
            pessoa_id = cadastrar_pessoa(nome, embedding)
            registrar_evento(
                pessoa_id,
                "CADASTRO_APROVADO",
                pontuacao_vida=pontuacao_vida,
                detalhe="Cadastro com prova de vida",
            )
            st.success(f"Pessoa cadastrada: {nome.strip()}")
            st.metric("Prova de vida", f"{pontuacao_vida:.3f}")
        except Exception as erro:
            registrar_evento(None, "CADASTRO_REJEITADO", detalhe=str(erro))
            st.error(str(erro))

with aba_tempo_real:
    st.subheader("Reconhecimento em movimento")
    pessoas_video = listar_pessoas_com_embedding()
    st.write(f"Pessoas disponíveis para reconhecimento: {len(pessoas_video)}")

    if not pessoas_video:
        st.warning("Cadastre pelo menos uma pessoa antes de iniciar a camera.")
    else:
        st.write(
            "Clique em START e permita o acesso a camera. "
            "Ao cadastrar outra pessoa, pare e inicie novamente o vídeo."
        )

        webrtc_streamer(
            key="reconhecimento-facial-movimento",
            mode=WebRtcMode.SENDRECV,
            rtc_configuration=RTC_CONFIGURATION,
            media_stream_constraints={"video": True, "audio": False},
            video_processor_factory=lambda: ProcessadorFacial(
                modelo, pessoas_video
            ),
            async_processing=True,
        )

with aba_consulta:
    st.subheader("Pessoas cadastradas")
    with DB_LOCK, conectar() as conn:
        pessoas = conn.execute(
            "SELECT id, nome, criado_em FROM pessoas ORDER BY nome"
        ).fetchall()
        eventos = conn.execute(
            """
            SELECT r.criado_em, r.resultado, p.nome,
                   r.similaridade, r.pontuacao_vida, r.detalhe
            FROM reconhecimentos r
            LEFT JOIN pessoas p ON p.id = r.pessoa_id
            ORDER BY r.id DESC
            LIMIT 100
            """
        ).fetchall()

    st.metric("Total de pessoas", len(pessoas))
    if pessoas:
        st.dataframe(
            [
                {"ID": p[0], "Nome": p[1], "Cadastro em": p[2]}
                for p in pessoas
            ],
            use_container_width=True,
            hide_index=True,
        )

        opcoes = {f"{p[1]} (ID {p[0]})": p[0] for p in pessoas}
        selecionado = st.selectbox("Pessoa para excluir", list(opcoes))
        if st.button("Excluir pessoa", type="secondary"):
            excluir_pessoa(opcoes[selecionado])
            st.success("Pessoa excluída. Recarregue a página.")
    else:
        st.info("Nenhuma pessoa cadastrada.")

    st.divider()
    st.subheader("Últimos 100 eventos")
    if eventos:
        st.dataframe(
            [
                {
                    "Data": e[0],
                    "Resultado": e[1],
                    "Pessoa": e[2] or "Desconhecido",
                    "Similaridade": (
                        round(e[3], 3) if e[3] is not None else None
                    ),
                    "Prova de vida": (
                        round(e[4], 3) if e[4] is not None else None
                    ),
                    "Detalhe": e[5],
                }
                for e in eventos
            ],
            use_container_width=True,
            hide_index=True,
        )
    else:
        st.info("Nenhum evento registrado.")
