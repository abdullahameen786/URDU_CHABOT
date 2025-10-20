import streamlit as st
import torch
import pickle
import os
import sys
import re
import unicodedata
from torch import nn
import math

# Add the parent directory to path so we can import our modules
current_dir = os.path.dirname(os.path.abspath(__file__))
if current_dir not in sys.path:
    sys.path.append(current_dir)

# Set page config and title
st.set_page_config(
    page_title="اردو چیٹ بوٹ",
    page_icon="💬",
    layout="centered",
    initial_sidebar_state="expanded",
)

# Custom CSS to make it RTL
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Noto+Nastaliq+Urdu&display=swap');
    .urdu-text {
        font-family: 'Noto Nastaliq Urdu', serif;
        direction: rtl;
        text-align: right;
    }
    .stTextInput, .stTextArea {
        direction: rtl;
    }
    .css-18e3th9 {
        padding-top: 2rem;
    }
    h1, h2, h3 {
        text-align: center;
    }
    .stButton>button {
        background-color: #4CAF50;
        color: white;
        border: none;
        padding: 10px 24px;
        text-align: center;
        text-decoration: none;
        display: inline-block;
        font-size: 16px;
        margin: 4px 2px;
        cursor: pointer;
        border-radius: 12px;
    }
</style>
""", unsafe_allow_html=True)

# Title and description
st.title("اردو چیٹ بوٹ")
st.markdown('<p class="urdu-text" style="font-size: 18px;">Transformer-based Urdu chatbot with span corruption and multi-head attention.</p>', unsafe_allow_html=True)

# Initialize session state for chat history
if 'chat_history' not in st.session_state:
    st.session_state.chat_history = []

# Define Vocab class for pickle loading
class Vocab:
    def __init__(self, tokens=None, specials=['<pad>', '<sos>', '<eos>', '<unk>', '٭']):
        self.itos = specials + (sorted(set(tokens)) if tokens else [])
        self.stoi = {token: idx for idx, token in enumerate(self.itos)}
        self.padding_idx = self.stoi['<pad>']
        self.default_index = self.stoi['<unk>']

    def __len__(self):
        return len(self.itos)

    def get(self, token, default=None):
        return self.stoi.get(token, self.default_index if default is None else default)

# Define required transformer components (minimal versions to support inference)
def normalize_urdu_text(text: str) -> str:
    """Normalize Urdu text by removing diacritics and standardizing Alef/Yeh forms."""
    if not isinstance(text, str):
        return ""
    text = ''.join(c for c in unicodedata.normalize('NFD', text) if unicodedata.category(c) != 'Mn')
    text = re.sub(r'[آأإ]', 'ا', text)
    text = re.sub(r'[ى]', 'ی', text)
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def tokenize_urdu(text: str) -> list:
    """Tokenize Urdu text into words."""
    return text.split()

class PositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        return x + self.pe[:, :x.size(1), :]

class MultiHeadAttention(nn.Module):
    def __init__(self, d_model: int, num_heads: int):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)

    def scaled_dot_product_attention(self, Q, K, V, mask=None):
        batch_size = Q.size(0)
        Q = Q.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        K = K.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        V = V.view(batch_size, -1, self.num_heads, self.d_k).transpose(1, 2)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        attn = torch.softmax(scores, dim=-1)
        context = torch.matmul(attn, V)
        context = context.transpose(1, 2).contiguous().view(batch_size, -1, self.d_model)
        return context, attn

    def forward(self, Q, K, V, mask=None):
        Q = self.W_q(Q)
        K = self.W_k(K)
        V = self.W_v(V)
        context, attn = self.scaled_dot_product_attention(Q, K, V, mask)
        output = self.W_o(context)
        return output, attn

class FeedForward(nn.Module):
    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.1):
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.linear2(self.dropout(self.relu(self.linear1(x))))

class EncoderLayer(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads)
        self.feed_forward = FeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        attn_output, _ = self.self_attn(x, x, x, mask)
        x = self.norm1(x + self.dropout(attn_output))
        ff_output = self.feed_forward(x)
        x = self.norm2(x + self.dropout(ff_output))
        return x

class DecoderLayer(nn.Module):
    def __init__(self, d_model: int, num_heads: int, d_ff: int, dropout: float):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, num_heads)
        self.cross_attn = MultiHeadAttention(d_model, num_heads)
        self.feed_forward = FeedForward(d_model, d_ff, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, enc_output, src_mask=None, tgt_mask=None):
        attn_output, _ = self.self_attn(x, x, x, tgt_mask)
        x = self.norm1(x + self.dropout(attn_output))
        attn_output, _ = self.cross_attn(x, enc_output, enc_output, src_mask)
        x = self.norm2(x + self.dropout(attn_output))
        ff_output = self.feed_forward(x)
        x = self.norm3(x + self.dropout(ff_output))
        return x

class Transformer(nn.Module):
    def __init__(self, src_vocab_size: int, tgt_vocab_size: int, src_pad_idx: int, tgt_pad_idx: int, d_model: int, num_heads: int, num_layers: int, d_ff: int, max_len: int, dropout: float):
        super().__init__()
        self.src_embedding = nn.Embedding(src_vocab_size, d_model, padding_idx=src_pad_idx)
        self.tgt_embedding = nn.Embedding(tgt_vocab_size, d_model, padding_idx=tgt_pad_idx)
        self.positional_encoding = PositionalEncoding(d_model, max_len)
        self.encoder_layers = nn.ModuleList([EncoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)])
        self.decoder_layers = nn.ModuleList([DecoderLayer(d_model, num_heads, d_ff, dropout) for _ in range(num_layers)])
        self.fc = nn.Linear(d_model, tgt_vocab_size)
        self.dropout = nn.Dropout(dropout)
        self.src_pad_idx = src_pad_idx
        self.tgt_pad_idx = tgt_pad_idx

    def generate_mask(self, src, tgt):
        src_mask = (src != self.src_pad_idx).unsqueeze(1).unsqueeze(2)
        tgt_mask = (tgt != self.tgt_pad_idx).unsqueeze(1).unsqueeze(3)
        seq_length = tgt.size(1)
        nopeak_mask = (1 - torch.triu(torch.ones(1, seq_length, seq_length), diagonal=1)).bool()
        tgt_mask = tgt_mask & nopeak_mask.to(tgt.device)
        return src_mask, tgt_mask

    def forward(self, src, tgt):
        src_mask, tgt_mask = self.generate_mask(src, tgt)
        src_embedded = self.dropout(self.positional_encoding(self.src_embedding(src)))
        tgt_embedded = self.dropout(self.positional_encoding(self.tgt_embedding(tgt)))
        enc_output = src_embedded
        for enc_layer in self.encoder_layers:
            enc_output = enc_layer(enc_output, src_mask)
        dec_output = tgt_embedded
        for dec_layer in self.decoder_layers:
            dec_output = dec_layer(dec_output, enc_output, src_mask, tgt_mask)
        output = self.fc(dec_output)
        return output

def beam_search(model, src, src_vocab, tgt_vocab, device, beam_width=5, max_len=50):
    model.eval()
    src = src.to(device)
    src_mask = (src != src_vocab.get('<pad>')).unsqueeze(1).unsqueeze(2)
    enc_output = model.positional_encoding(model.src_embedding(src))
    for enc_layer in model.encoder_layers:
        enc_output = enc_layer(enc_output, src_mask)
    beams = [(torch.tensor([tgt_vocab.get('<sos>')], device=device), 0.0)]
    completed = []
    for _ in range(max_len):
        new_beams = []
        for seq, score in beams:
            if seq[-1].item() == tgt_vocab.get('<eos>'):
                completed.append((seq, score))
                continue
            input_seq = seq.unsqueeze(0)
            tgt_mask = (input_seq != tgt_vocab.get('<pad>')).unsqueeze(1).unsqueeze(3)
            seq_length = input_seq.size(1)
            nopeak_mask = (1 - torch.triu(torch.ones(1, seq_length, seq_length), diagonal=1)).bool()
            tgt_mask = tgt_mask & nopeak_mask.to(input_seq.device)
            dec_output = model.positional_encoding(model.tgt_embedding(input_seq))
            for dec_layer in model.decoder_layers:
                dec_output = dec_layer(dec_output, enc_output, src_mask, tgt_mask)
            output = model.fc(dec_output[:, -1, :])
            probs = torch.softmax(output, dim=-1)
            top_probs, top_indices = probs.topk(beam_width)
            for i in range(beam_width):
                new_seq = torch.cat([seq, top_indices[0, i].unsqueeze(0)])
                new_score = score - torch.log(top_probs[0, i]).item()
                new_beams.append((new_seq, new_score))
        beams = sorted(new_beams, key=lambda x: x[1])[:beam_width]
        if len(completed) >= beam_width:
            break
    best_beam = min(completed or beams, key=lambda x: x[1])[0]
    return [tgt_vocab.itos[idx] for idx in best_beam if idx != tgt_vocab.get('<pad>') and idx != tgt_vocab.get('<sos>')]

@st.cache_resource
def load_model():
    try:
        # Load vocabularies with custom unpickler
        class CustomUnpickler(pickle.Unpickler):
            def find_class(self, module, name):
                if name == 'Vocab':
                    return Vocab
                return super().find_class(module, name)
        
        with open(os.path.join(current_dir, 'src_vocab.pkl'), 'rb') as f:
            src_vocab = CustomUnpickler(f).load()
        with open(os.path.join(current_dir, 'tgt_vocab.pkl'), 'rb') as f:
            tgt_vocab = CustomUnpickler(f).load()
            
        # Initialize model
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        model = Transformer(
            src_vocab_size=len(src_vocab),
            tgt_vocab_size=len(tgt_vocab),
            src_pad_idx=src_vocab.get('<pad>'),
            tgt_pad_idx=tgt_vocab.get('<pad>'),
            d_model=256,
            num_heads=2,
            num_layers=2,
            d_ff=1024,
            max_len=50,
            dropout=0.1
        ).to(device)
        
        # Load trained weights
        model_path = os.path.join(current_dir, 'best_transformer_urdu.pth')
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.eval()
        
        st.success("Model loaded successfully!")
        return model, src_vocab, tgt_vocab, device
    except Exception as e:
        st.error(f"Error loading model: {str(e)}")
        return None, None, None, None

# Chat function
def chat_with_model(input_text, decoding_strategy, model, src_vocab, tgt_vocab, device):
    try:
        input_text = normalize_urdu_text(input_text)
        if not input_text:
            return "معاف کیجیے، براہ کرم درست ان پٹ دیں۔"
        tokens = ['<sos>'] + tokenize_urdu(input_text)[:48] + ['<eos>']
        src_ids = [src_vocab.get(token) for token in tokens]
        src_ids += [src_vocab.get('<pad>')] * (50 - len(src_ids))
        src_tensor = torch.tensor([src_ids], dtype=torch.long).to(device)

        if decoding_strategy == "گریڈی":
            model.eval()
            with torch.no_grad():
                tgt = torch.tensor([[tgt_vocab.get('<sos>')]], dtype=torch.long).to(device)
                for _ in range(50):
                    output = model(src_tensor, tgt)
                    next_token = torch.argmax(output[:, -1, :], dim=-1).item()
                    if next_token == tgt_vocab.get('<eos>'):
                        break
                    tgt = torch.cat([tgt, torch.tensor([[next_token]], device=device)], dim=1)
                response = [tgt_vocab.itos[idx] for idx in tgt[0].cpu().numpy() if idx != tgt_vocab.get('<pad>') and idx != tgt_vocab.get('<sos>')]
        else:
            response = beam_search(model, src_tensor, src_vocab, tgt_vocab, device, beam_width=5)

        response_text = ' '.join([token for token in response if token != '<eos>'])
        return response_text
    except Exception as e:
        return f"خطا: {str(e)}"

# Load the model
with st.spinner("چیٹ بوٹ لوڈ ہو رہا ہے..."):
    model, src_vocab, tgt_vocab, device = load_model()

# Create a container for the chat interface
chat_container = st.container()

# Decoding strategy selection
col1, col2 = st.columns([3, 1])
with col2:
    decoding_strategy = st.selectbox(
        "ڈیکوڈنگ حکمت عملی",
        ["گریڈی", "بیم سرچ"],
    )

# Store the current input for later use
if "previous_input" not in st.session_state:
    st.session_state.previous_input = ""

# Input text area
with col1:
    user_input = st.text_area("آپ کا سوال", height=80, key="user_input", placeholder="آپ کا پیغام یہاں لکھیں...")

# When the user submits a message
if st.button("ارسال کریں", key="send"):
    if user_input:
        with st.spinner('جواب تیار کر رہا ہے...'):
            # Store current input before processing
            current_input = user_input
            
            # Process the user message and get the bot's response
            bot_response = chat_with_model(user_input, decoding_strategy, model, src_vocab, tgt_vocab, device)
            
            # Add the message to chat history
            st.session_state.chat_history.append({"user": current_input, "bot": bot_response})
            
            # Store the input to be cleared on next rerun
            st.session_state.previous_input = current_input
            
            # Force a rerun to clear the input widget
            st.rerun()

# Clear input after message was sent (on rerun)
if st.session_state.previous_input and st.session_state.previous_input == user_input:
    # This is a workaround - we can't directly set widget values
    st.session_state.previous_input = ""
    # Will use JavaScript to clear the field

# Display chat history
with chat_container:
    if st.session_state.chat_history:
        st.markdown('<h2 class="urdu-text">گفتگو</h2>', unsafe_allow_html=True)
        for message in st.session_state.chat_history:
            col1, col2 = st.columns([1, 5])
            with col1:
                st.markdown("👤")
            with col2:
                st.markdown(f'<p class="urdu-text">{message["user"]}</p>', unsafe_allow_html=True)
            
            col1, col2 = st.columns([1, 5])
            with col1:
                st.markdown("🤖")
            with col2:
                st.markdown(f'<p class="urdu-text">{message["bot"]}</p>', unsafe_allow_html=True)
            
            st.markdown("---")
    else:
        st.markdown('<p class="urdu-text">اپنا سوال پوچھ کر گفتگو شروع کریں</p>', unsafe_allow_html=True)

# Add JavaScript to clear the input after submission
if st.session_state.previous_input == "":
    st.markdown("""
    <script>
    // Use JavaScript to clear the textarea
    document.addEventListener('DOMContentLoaded', function() {
        setTimeout(function() {
            const textareas = document.querySelectorAll('textarea');
            for (let i = 0; i < textareas.length; i++) {
                if (textareas[i].placeholder === "آپ کا پیغام یہاں لکھیں...") {
                    textareas[i].value = '';
                }
            }
        }, 100);
    });
    </script>
    """, unsafe_allow_html=True)

# Footer
st.markdown("""
<div style='text-align: center; padding: 10px; margin-top: 50px;'>
    <p>Developed with ❤️ for NLP Assignment</p>
</div>
""", unsafe_allow_html=True)
