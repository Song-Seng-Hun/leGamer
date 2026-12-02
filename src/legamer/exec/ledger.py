"""Bounded-memory receipts; filesystem flush never holds an execution lock."""
from collections import deque
from dataclasses import asdict
from pathlib import Path
import json,os,queue,threading

class ReceiptLedger:
    def __init__(self,path=None):
        self.rows=deque(maxlen=8192);self.errors=[];self.closed=False;self.lock=threading.Lock()
        self.queue=queue.Queue(maxsize=2048);self.fp=None;self.worker=None
        if path is not None:
            path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);self.fp=path.open('x',encoding='utf-8',newline='\n')
            self.worker=threading.Thread(target=self._write,daemon=True,name='legamer-receipts');self.worker.start()
    def append(self,receipt):
        row=asdict(receipt)
        with self.lock:
            if self.closed:raise RuntimeError('ledger closed')
            self.rows.append(row)
        if self.fp is not None:
            try:self.queue.put_nowait(row)
            except queue.Full:self.errors.append('receipt queue full');raise OSError('receipt queue full')
    def _write(self):
        try:
            while True:
                try:item=self.queue.get(timeout=.1)
                except queue.Empty:
                    if self.closed:break
                    continue
                if item is None:break
                try:self.fp.write(json.dumps(item,allow_nan=False)+'\n');self.fp.flush();os.fsync(self.fp.fileno())
                except (OSError,TypeError,ValueError) as e:self.errors.append(str(e))
        finally:self.fp.close()
    def close(self):
        if self.closed:return
        self.closed=True
        if self.worker is not None:
            try:self.queue.put_nowait(None)
            except queue.Full:self.errors.append('close queue full; draining asynchronously')
            self.worker.join(2.)
            if self.worker.is_alive():self.errors.append('receipt flush still pending')
