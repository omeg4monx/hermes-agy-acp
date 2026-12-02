# hermes-agy-acp (v3)

Plugin **Antigravity ACP (`agy-acp`)** untuk **Hermes Agent** (`>= v0.23.5`).  
Plugin ini menghubungkan Hermes ke model-model Google Antigravity lewat `agy acp --stdio` secara portabel—tanpa perlu *patch* ke core Hermes dan bisa langsung dipakai di laptop mana saja.

---

## Prasyarat

1. **Antigravity CLI (`agy` 1.5.x+)** yang sudah mendukung `agy acp` dan sudah login:
   ```bash
   agy --version && agy acp --help
   agy   # jalankan sekali untuk login akun Google
   ```
2. **Hermes Agent (`>= v0.23.5`)** sudah terpasang.

---

## Cara Pasang & Pakai (Termasuk di Laptop Baru)

1. **Clone repo ini** (atau salin foldernya):
   ```bash
   git clone https://github.com/omeg4monx/hermes-agy-acp.git ~/workspace/projects/hermes-agy-acp
   ```
2. **Pasang & aktifkan di Hermes**:
   ```bash
   mkdir -p ~/.hermes/plugins
   ln -sfn ~/workspace/projects/hermes-agy-acp ~/.hermes/plugins/agy-acp
   hermes plugins enable agy-acp
   ```
   *(Kalau tidak mau pakai symlink, cukup salin isi folder ini ke `~/.hermes/plugins/agy-acp`.)*
3. **Pilih provider & model**:
   ```bash
   hermes model
   ```
   Pilih **Antigravity ACP (v3)** (`agy-acp`), lalu pilih model yang tersedia di akun `agy` kamu (misalnya `gemini-4-hydrogen-medium`).
4. **Langsung chat**:
   ```bash
   hermes chat -q "Run 'hostname' and report it." --provider agy-acp --model gemini-4-hydrogen-medium
   ```

### Jika Ganti Akun di `agy` CLI
* Saat membuka `/model` di Hermes, plugin otomatis mengecek perubahan file kredensial `agy` (`~/.gemini/antigravity-cli/credential-user-scope` & `settings.json`) dan memuat ulang daftar model sesuai akun baru.
* Kamu juga bisa memaksa refresh kapan saja lewat `/model --refresh`.

---

## Cara Kerja / Workflow ACP

Secara sederhana, plugin ini berperan sebagai **penerjemah** antara format OpenAI Chat Completions (yang dipakai Hermes) dan protokol JSON-RPC 2.0 `agy acp --stdio`:

```mermaid
sequenceDiagram
    participant H as Hermes Agent
    participant P as provider_adapter.py
    participant A as acp_client.py (Warm Pool)
    participant G as agy acp --stdio
    participant M as mcp_bridge.py

    H->>P: chat.completions.create(messages, tools)
    P->>P: Hitung delta pesan baru (session_store.py)
    P->>A: Ambil proses agy warm dari ACPProcessPool
    A->>G: session/load atau session/new (+ systemPrompt & mcpServers)
    G->>M: tools/list (daftar tool Hermes)
    A->>G: session/prompt (kirim delta pesan)
    alt Model menjawab teks
        G-->>A: agent_thought_chunk / agent_message_chunk
        A-->>H: Stream chunk ke Hermes
    else Model memanggil tool Hermes
        G-->>M: tools/call -> "pending-host-execution"
        G-->>A: session/update (tool_call)
        A->>G: session/cancel (hentikan eksekusi di sisi agy)
        A-->>H: Kembalikan tool_calls ke Hermes untuk dijalankan di host
    end
```

### Poin Penting di Balik Layar
1. **Pure Wire-Only MCP (`mcp_bridge.py`)**  
   Daftar tool Hermes diiklankan ke `agy` lewat MCP stdio tanpa menulis file capture ke disk. Saat `agy` memanggil tool Hermes, `mcp_bridge.py` langsung membalas `pending-host-execution`, lalu `acp_client.py` menangkap event `tool_call` dari stream ACP, mengirim `session/cancel` ke `agy`, dan menyerahkan eksekusi tool sepenuhnya ke host Hermes.
2. **Selective Permission (`acp_client.py`)**  
   Permintaan izin dari `agy` hanya disetujui otomatis untuk tool milik server `hermes` (`mcp_hermes_*` / `call_mcp_tool`). Akses file langsung (`fs/read_text_file`, `fs/write_text_file`) dari sisi `agy` ditolak agar kontrol tetap di Hermes.
3. **Session Continuity & Delta (`session_store.py`)**  
   `session_id` dan hash pesan disimpan di `~/.hermes/cache/agy-acp/sessions.json` (aman untuk multi-proses dengan `fcntl.flock`). Pada turn berikutnya, plugin me-resume sesi lewat `session/load` dan hanya mengirim pesan baru (*delta*), bukan mengulang seluruh riwayat chat.
4. **Warm Process Pool (`ACPProcessPool`)**  
   Proses `agy acp --stdio` yang sudah aktif disimpan di pool agar turn berikutnya tidak perlu menunggu *cold start* proses baru.

---

## Konfigurasi Opsional (Environment Variables)

| Variabel | Default | Fungsi |
|---|---|---|
| `AGY_ACP_COMMAND` | `agy` | Path/nama binary CLI `agy` |
| `AGY_ACP_ARGS` | `acp --stdio` | Argumen saat menjalankan `agy` |
| `AGY_ACP_MODEL_PROMPTS` | `~/.hermes/agy-acp-model-prompts.json` | Override mapping prompt per model |
| `AGY_ACP_DIRECTIVE_MAX` | `16000` | Batas karakter maksimum prompt sistem/suffix |
| `AGY_ACP_CHUNK_CHARS` | `120000` | Ukuran chunk maksimum per `session/prompt` |
| `AGY_ACP_TOOL_DESC_MAX` | `1024` | Batas panjang deskripsi tool pada manifest MCP |

Override prompt kustom juga bisa ditaruh di `~/.hermes/agy-acp-prompts/` (`default.md`, `suffix.md`, atau file lain yang dipetakan lewat `agy-acp-model-prompts.json`).

---

## Menjalankan Test

```bash
./tests/run.sh -q
```
