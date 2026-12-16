"""Selection regressions; external executable probes are bounded CPU-only stubs."""
from pathlib import Path
import os,subprocess
import pytest
import legamer.dataset.video as video


@pytest.fixture
def candidates(tmp_path,monkeypatch):
    first=tmp_path/'old'/'ffmpeg.exe';second=tmp_path/'new'/'ffmpeg.exe'
    monkeypatch.delenv('LEGAMER_FFMPEG',raising=False)
    monkeypatch.setenv('PATH',str(first.parent)+os.pathsep+str(second.parent))
    searches=[]
    def which(cmd,path=None):
        searches.append((cmd,path))
        return str(first) if path is None or path==str(first.parent) else str(second)
    monkeypatch.setattr(video.shutil,'which',which)
    return first,second,searches


@pytest.mark.parametrize('bad',['hide_banner','encoder','timeout','launch_error','signature'])
def test_path_rejects_bad_first_and_returns_capable_second(candidates,monkeypatch,bad):
    first,second,_=candidates;calls=[]
    def run(args,**kwargs):
        calls.append(args);assert kwargs['timeout']<=10 and not kwargs.get('shell',False)
        assert kwargs['stdin']==subprocess.DEVNULL
        if args[0]==str(first):
            if bad=='timeout':raise subprocess.TimeoutExpired(args,10)
            if bad=='launch_error':raise OSError('cannot execute')
            if bad=='signature':return subprocess.CompletedProcess(args,0,b'not ffmpeg',b'')
            if bad=='hide_banner' and '-hide_banner' in args:return subprocess.CompletedProcess(args,1,b'',b"Unrecognized option 'hide_banner'")
            if bad=='encoder' and '-encoders' in args:return subprocess.CompletedProcess(args,0,b' V....D libx264rgb RGB only\n',b'')
        out=b'ffmpeg version test\n' if '-version' in args else b' V....D libx264 H264 encoder\n'
        return subprocess.CompletedProcess(args,0,out,b'')
    monkeypatch.setattr(video.subprocess,'run',run)
    assert video.ffmpeg_path()==str(second.resolve())
    assert calls[-2:]==[[str(second),'-hide_banner','-loglevel','error','-version'],
                      [str(second),'-hide_banner','-loglevel','error','-encoders']]


def test_all_candidates_rejected_with_names_and_reasons(candidates,monkeypatch):
    first,second,_=candidates
    monkeypatch.setattr(video.subprocess,'run',lambda args,**kw:subprocess.CompletedProcess(args,1,b'',b'unsupported option'))
    with pytest.raises(RuntimeError) as err:video.ffmpeg_path()
    assert str(first) in str(err.value) and str(second) in str(err.value) and 'unsupported option' in str(err.value)


@pytest.mark.parametrize('source',['argument','environment'])
def test_explicit_selection_fails_closed_without_search(candidates,monkeypatch,source):
    first,_,searches=candidates
    if source=='environment':monkeypatch.setenv('LEGAMER_FFMPEG',str(first))
    monkeypatch.setattr(video.subprocess,'run',lambda args,**kw:subprocess.CompletedProcess(args,1,b'',b'unsupported'))
    with pytest.raises(RuntimeError,match='unsupported'):
        video.ffmpeg_path(first if source=='argument' else None)
    assert searches==[]


def test_argument_wins_over_environment_and_valid_probe(candidates,monkeypatch):
    first,second,searches=candidates;monkeypatch.setenv('LEGAMER_FFMPEG',str(first));calls=[]
    def run(args,**kw):
        calls.append(args)
        return subprocess.CompletedProcess(args,0,b'ffmpeg version test\n' if '-version' in args else b' V....D libx264 default\n',b'')
    monkeypatch.setattr(video.subprocess,'run',run)
    assert video.ffmpeg_path(second)==str(second.resolve())
    assert all(args[0]==str(second) for args in calls) and not searches


def test_empty_path_uses_defpath_and_duplicate_candidates_probe_once(candidates,monkeypatch):
    first,_,searches=candidates;monkeypatch.setenv('PATH','')
    monkeypatch.setattr(video.os,'defpath',str(first.parent)+os.pathsep+str(first.parent))
    calls=[]
    monkeypatch.setattr(video.subprocess,'run',lambda args,**kw:calls.append(args) or subprocess.CompletedProcess(args,1,b'',b'unusable'))
    with pytest.raises(RuntimeError):video.ffmpeg_path()
    assert len(calls)==1 and all(p==str(first.parent) for _,p in searches)


@pytest.mark.parametrize('source',['argument','environment'])
def test_empty_explicit_selection_does_not_fall_back(candidates,monkeypatch,source):
    _,_,searches=candidates
    if source=='environment':monkeypatch.setenv('LEGAMER_FFMPEG','')
    with pytest.raises(RuntimeError):video.ffmpeg_path('' if source=='argument' else None)
    assert searches==[]


@pytest.mark.skipif(os.name!='nt',reason='Windows PATHEXT search')
@pytest.mark.parametrize('same_directory',[False,True])
def test_real_which_pathex_and_directory_order(tmp_path,monkeypatch,same_directory):
    first=tmp_path/'old'/'ffmpeg.com';second=(first.parent if same_directory else tmp_path/'new')/'ffmpeg.exe'
    for p in (first,second):p.parent.mkdir(exist_ok=True);p.touch()
    monkeypatch.delenv('LEGAMER_FFMPEG',raising=False)
    monkeypatch.setenv('PATH',str(first.parent)+os.pathsep+str(second.parent))
    monkeypatch.setenv('PATHEXT','.COM;.EXE')
    calls=[]
    def run(args,**kw):
        calls.append(args)
        if os.path.normcase(args[0])==os.path.normcase(str(first)):
            return subprocess.CompletedProcess(args,1,b'',b'no hide_banner')
        return subprocess.CompletedProcess(args,0,b'ffmpeg version test\n' if '-version' in args else b' V....D libx264 encoder\n',b'')
    monkeypatch.setattr(video.subprocess,'run',run)
    assert os.path.normcase(video.ffmpeg_path())==os.path.normcase(str(second))
    assert calls[0][0].lower().endswith('ffmpeg.com')


@pytest.mark.skipif(os.name!='nt',reason='Windows shell wrapper exclusion')
def test_shell_wrappers_never_execute_or_shadow_native_binary(tmp_path,monkeypatch):
    (tmp_path/'ffmpeg.cmd').touch();(tmp_path/'ffmpeg.exe').touch()
    monkeypatch.delenv('LEGAMER_FFMPEG',raising=False);monkeypatch.setenv('PATH',str(tmp_path));monkeypatch.setenv('PATHEXT','.CMD;.EXE')
    calls=[]
    def run(args,**kw):
        calls.append(args);assert args[0].lower().endswith('.exe')
        return subprocess.CompletedProcess(args,0,b'ffmpeg version test\n' if '-version' in args else b' V....D libx264 encoder\n',b'')
    monkeypatch.setattr(video.subprocess,'run',run)
    assert video.ffmpeg_path().lower().endswith('.exe')
    with pytest.raises(RuntimeError,match='no shell wrappers'):video.ffmpeg_path(tmp_path/'ffmpeg.cmd')
    assert len(calls)==2


@pytest.mark.skipif(os.name!='nt',reason='persistent cache requires fixed Windows NTFS')
def test_static_capabilities_reused_and_invalidated_with_restored_mtime(tmp_path,monkeypatch):
    from legamer.tools.stt_model_hash import _on_local_ntfs

    if not _on_local_ntfs(tmp_path):
        pytest.skip('requires fixed NTFS')
    monkeypatch.setenv('LOCALAPPDATA', str(tmp_path/'profile'))
    config=b'--enable-static --enable-libx264'
    binary=tmp_path/'ffmpeg.exe'
    binary.write_bytes(config+b'\0'+bytes(1024**2))
    calls=[]

    def run(args, **kwargs):
        calls.append(args[-1])
        rows={'-version': b'ffmpeg version fixture\nconfiguration: '+config+b'\n',
              '-encoders': b' V....D libx264 encoder\n',
              'full': b'  -fps_mode mode\n'}
        return subprocess.CompletedProcess(args,0,rows[args[-1]],b'')

    def probe():
        video._CAPABILITY_CACHE.clear()
        video._DECODE_SYNC_CACHE.clear()
        assert video.ffmpeg_path(binary)==str(binary.resolve())
        assert video._decode_sync_args(binary)==('-fps_mode','passthrough')

    monkeypatch.setattr(video.subprocess,'run',run)
    probe()
    assert calls==['-version','-encoders','full']
    calls.clear()
    probe()
    assert calls==[]

    before=binary.stat()
    with binary.open('r+b') as stream:
        stream.write(b'x')  # Same size, but the launcher no longer embeds its reported config.
    os.utime(binary,ns=(before.st_atime_ns,before.st_mtime_ns))
    after=binary.stat()
    assert (after.st_size,after.st_mtime_ns)==(before.st_size,before.st_mtime_ns)
    probe()
    probe()
    assert calls==['-version','-encoders','full']*2


def test_empty_path_entries_do_not_implicitly_search_cwd(tmp_path,monkeypatch):
    monkeypatch.delenv('LEGAMER_FFMPEG',raising=False);monkeypatch.setenv('PATH',os.pathsep)
    def forbidden(*args,**kw):raise AssertionError('empty PATH entries must not search cwd')
    monkeypatch.setattr(video.shutil,'which',forbidden)
    with pytest.raises(RuntimeError,match='no executable found'):video.ffmpeg_path()
