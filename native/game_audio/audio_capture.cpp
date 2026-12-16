#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <audioclient.h>
#include <audioclientactivationparams.h>
#include <mmdeviceapi.h>
#include <wrl.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

using Microsoft::WRL::ComPtr;
using Microsoft::WRL::FtmBase;
using Microsoft::WRL::Make;
using Microsoft::WRL::RuntimeClass;
using Microsoft::WRL::RuntimeClassFlags;
using Microsoft::WRL::ClassicCom;

static void check(HRESULT code, const char* step) {
    if (FAILED(code)) {
        std::fprintf(stderr, "%s (0x%08lX)\n", step, static_cast<unsigned long>(code));
        throw std::runtime_error(step);
    }
}

struct Handle {
    HANDLE value;
    explicit Handle(HANDLE h) : value(h) {}
    Handle(const Handle&) = delete;
    ~Handle() { close(); }
    void close() {
        if (value && value != INVALID_HANDLE_VALUE) CloseHandle(value);
        value = INVALID_HANDLE_VALUE;
    }
};

struct Completion : RuntimeClass<RuntimeClassFlags<ClassicCom>, IActivateAudioInterfaceCompletionHandler, FtmBase> {
    Handle ready{CreateEventW(nullptr, TRUE, FALSE, nullptr)};
    ComPtr<IAudioClient> client;
    HRESULT result = E_UNEXPECTED;

    HRESULT STDMETHODCALLTYPE ActivateCompleted(IActivateAudioInterfaceAsyncOperation* op) override {
        ComPtr<IUnknown> instance;
        HRESULT activation = E_FAIL;
        result = op->GetActivateResult(&activation, &instance);
        if (SUCCEEDED(result)) result = activation;
        if (SUCCEEDED(result)) result = instance.As(&client);
        SetEvent(ready.value);
        return S_OK;
    }
};

constexpr DWORD frame_bytes = 8;
constexpr DWORD sample_rate = 48000;

struct Parts {
    std::filesystem::path root;
    DWORD limit;
    Handle file{INVALID_HANDLE_VALUE};
    DWORD used = 0;
    unsigned index = 0;
    uint64_t frames = 0;
    bool reliable = true;
    std::filesystem::path active;

    void publish() {
        if (file.value == INVALID_HANDLE_VALUE) return;
        file.close();
        if (!reliable) return;
        auto closed = active;
        closed.replace_extension(L".pcm");
        if (!MoveFileExW(active.c_str(), closed.c_str(), 0))
            check(HRESULT_FROM_WIN32(GetLastError()), "publish closed PCM part");
    }

    void mark_clock(uint64_t qpc) {
        if (!qpc) return;
        auto path = root / L"clock.pending";
        Handle clock{CreateFileW(path.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW,
                                 FILE_ATTRIBUTE_NORMAL, nullptr)};
        if (clock.value == INVALID_HANDLE_VALUE) check(HRESULT_FROM_WIN32(GetLastError()), "open audio clock");
        char text[32];
        const DWORD size = static_cast<DWORD>(sprintf_s(text, "%llu\n", qpc));
        DWORD written = 0;
        if (!WriteFile(clock.value, text, size, &written, nullptr) || written != size)
            throw std::runtime_error("write audio clock");
        clock.close();
        if (!MoveFileExW(path.c_str(), (root / L"clock.txt").c_str(), 0))
            check(HRESULT_FROM_WIN32(GetLastError()), "publish audio clock");
    }

    void append(const BYTE* data, DWORD count) {
        while (count) {
            if (file.value == INVALID_HANDLE_VALUE) {
                wchar_t name[24];
                swprintf_s(name, L"%08u.writing", index++);
                active = root / name;
                file.value = CreateFileW(active.c_str(), GENERIC_WRITE, FILE_SHARE_READ,
                                         nullptr, CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
                if (file.value == INVALID_HANDLE_VALUE) check(HRESULT_FROM_WIN32(GetLastError()), "open PCM part");
                used = 0;
            }
            const DWORD bytes = std::min(count, limit - used);
            DWORD written = 0;
            if (!WriteFile(file.value, data, bytes, &written, nullptr))
                check(HRESULT_FROM_WIN32(GetLastError()), "write PCM part");
            if (written != bytes) throw std::runtime_error("short PCM write");
            used += bytes;
            frames += bytes / frame_bytes;
            count -= bytes;
            data += bytes;
            if (used == limit) publish();
        }
    }
};

static int capture(DWORD pid, const wchar_t* folder, DWORD limit) {
    auto completion = Make<Completion>();
    if (!completion || !completion->ready.value) throw std::runtime_error("initialize activation event");
    AUDIOCLIENT_ACTIVATION_PARAMS params{};
    params.ActivationType = AUDIOCLIENT_ACTIVATION_TYPE_PROCESS_LOOPBACK;
    params.ProcessLoopbackParams.TargetProcessId = pid;
    params.ProcessLoopbackParams.ProcessLoopbackMode = PROCESS_LOOPBACK_MODE_INCLUDE_TARGET_PROCESS_TREE;
    PROPVARIANT config{};
    config.vt = VT_BLOB;
    config.blob.cbSize = sizeof(params);
    config.blob.pBlobData = reinterpret_cast<BYTE*>(&params);
    ComPtr<IActivateAudioInterfaceAsyncOperation> operation;
    check(ActivateAudioInterfaceAsync(VIRTUAL_AUDIO_DEVICE_PROCESS_LOOPBACK, __uuidof(IAudioClient),
                                      &config, completion.Get(), &operation), "activate process loopback");
    if (WaitForSingleObject(completion->ready.value, 8000) != WAIT_OBJECT_0)
        throw std::runtime_error("process loopback activation timed out");
    check(completion->result, "process loopback activation");

    WAVEFORMATEX format{WAVE_FORMAT_IEEE_FLOAT, 2, sample_rate, sample_rate * frame_bytes, frame_bytes, 32, 0};
    auto& client = completion->client;
    check(client->Initialize(AUDCLNT_SHAREMODE_SHARED, AUDCLNT_STREAMFLAGS_LOOPBACK |
                             AUDCLNT_STREAMFLAGS_EVENTCALLBACK | AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM,
                             0, 0, &format, nullptr), "start 48 kHz float loopback format");
    Handle sample{CreateEventW(nullptr, FALSE, FALSE, nullptr)};
    if (!sample.value) throw std::runtime_error("create audio event");
    check(client->SetEventHandle(sample.value), "set audio event");
    ComPtr<IAudioCaptureClient> packets;
    check(client->GetService(IID_PPV_ARGS(&packets)), "get audio packets");
    Parts spool{folder, limit};
    std::vector<BYTE> silence;
    uint64_t first_qpc = 0, max_clock_error = 0;
    unsigned glitches = 0, timestamp_errors = 0;
    LARGE_INTEGER start{}, frequency{};
    QueryPerformanceCounter(&start);
    QueryPerformanceFrequency(&frequency);
    check(client->Start(), "start process loopback");
    std::printf("READY %lld %lld\n", start.QuadPart, frequency.QuadPart);
    std::fflush(stdout);
    bool stopping = false;
    do {
        const DWORD ready = WaitForSingleObject(sample.value, 20);
        if (ready != WAIT_OBJECT_0 && ready != WAIT_TIMEOUT) throw std::runtime_error("wait for audio packet");
        HANDLE control = GetStdHandle(STD_INPUT_HANDLE);
        DWORD available = 0;
        stopping = !PeekNamedPipe(control, nullptr, 0, nullptr, &available, nullptr) || available != 0;
        for (;;) {
            UINT32 next = 0;
            check(packets->GetNextPacketSize(&next), "query audio packet");
            if (!next) break;
            BYTE* data = nullptr;
            DWORD flags = 0;
            UINT32 frames = 0;
            UINT64 qpc = 0;
            check(packets->GetBuffer(&data, &frames, &flags, nullptr, &qpc), "receive audio packet");
            const bool bad_time = flags & AUDCLNT_BUFFERFLAGS_TIMESTAMP_ERROR;
            if (spool.frames == 0 && !bad_time) {
                first_qpc = qpc;
                spool.mark_clock(qpc);
            }
            if (spool.frames && (flags & AUDCLNT_BUFFERFLAGS_DATA_DISCONTINUITY)) {
                ++glitches;
                spool.reliable = false;
            }
            if (first_qpc && !bad_time) {
                const uint64_t expected = first_qpc + spool.frames * 10000000 / sample_rate;
                max_clock_error = std::max(max_clock_error, qpc > expected ? qpc - expected : expected - qpc);
            }
            if (bad_time) ++timestamp_errors;
            const DWORD bytes = frames * frame_bytes;
            if (flags & AUDCLNT_BUFFERFLAGS_SILENT) {
                silence.resize(bytes, 0);
                data = silence.data();
            }
            spool.append(data, bytes);
            check(packets->ReleaseBuffer(frames), "release audio packet");
        }
    } while (!stopping);
    check(client->Stop(), "stop process loopback");
    spool.publish();
    std::printf("DONE %llu %llu %llu %u %u\n", spool.frames, first_qpc, max_clock_error, glitches, timestamp_errors);
    return 0;
}

int wmain(int argc, wchar_t** argv) {
    if (argc != 4) return 2;
    const DWORD pid = wcstoul(argv[1], nullptr, 10);
    const DWORD limit = wcstoul(argv[3], nullptr, 10);
    if (!pid || limit < frame_bytes || limit > 1073741824 || limit % frame_bytes) return 2;
    if (FAILED(CoInitializeEx(nullptr, COINIT_MULTITHREADED))) return 1;
    int result = 1;
    try { result = capture(pid, argv[2], limit); }
    catch (const std::exception& error) { std::fprintf(stderr, "%s\n", error.what()); }
    CoUninitialize();
    return result;
}
