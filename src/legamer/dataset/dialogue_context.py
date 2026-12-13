"""Causal recorded screen + raw-input context for offline commentary teachers."""
from bisect import bisect_left, bisect_right
from contextlib import closing
from operator import attrgetter, itemgetter
from pathlib import Path
import base64,hashlib,io

class RecordedDialogueContext:
    """Only finalized recording assets, never evaluator outcomes or future input.

    Two screen observations within the preceding2s are packed in chronological
    order. The latest must be<=1s old. ReplayEnv verifies recorded asset hashes;
    no live capture, OS hooks, input execution or ML is used.
    """
    def __init__(self,dataset_root):
        self.root=Path(dataset_root);self.sources={}

    def __call__(self,episode_id,tick_ns):
        from .replay import ReplayEnv
        from PIL import Image
        import numpy as np
        if episode_id not in self.sources:self.sources[episode_id]=ReplayEnv(self.root,episode_id)
        source=self.sources[episode_id]
        # Replay validates time order and capture/occurrence <= availability.
        window_start = tick_ns - 2_000_000_000
        frame_time = itemgetter('available_ns')
        latest = bisect_right(source.frames, tick_ns, key=frame_time) - 1
        if latest < 0 or tick_ns - frame_time(source.frames[latest]) > 1_000_000_000:
            return None
        last = source.frames[latest]
        earlier = bisect_right(source.frames, frame_time(last) - 500_000_000,
                               hi=latest, key=frame_time) - 1
        selected = [last]
        if earlier >= 0 and frame_time(source.frames[earlier]) >= window_start:
            selected.insert(0, source.frames[earlier])
        indices=[r['video_index'] for r in selected]
        start, stop = indices[0], indices[-1] + 1
        if source.indexed_video:
            decoded = source.indexed_images(start, stop)
            pixels_by_frame = [decoded[index - start] for index in indices]
        else:
            # CFR and VFR without PyAV still use the verified sequential reader.
            with closing(source.observations()) as observations:
                pixels_by_frame = [obs.image for index, obs in zip(range(stop), observations)
                                   if index in indices]
        images = []
        for frame in pixels_by_frame:
            im = Image.fromarray(np.ascontiguousarray(frame.transpose(1,2,0)))
            im.thumbnail((384,384))
            images.append(im)
        canvas=Image.new('RGB',(sum(im.width for im in images),max(im.height for im in images)))
        x=0
        for im in images:canvas.paste(im,(x,0));x+=im.width
        stream=io.BytesIO();canvas.save(stream,format='PNG');pixels=stream.getvalue()
        event_time = attrgetter('available_ns')
        first_event = bisect_left(source.raw, window_start, key=event_time)
        event_stop = bisect_right(source.raw, tick_ns, lo=first_event, key=event_time)
        event_count = event_stop - first_event
        actions = [
            dict(available_ns=e.available_ns, kind=e.kind, channel=e.channel,
                 value=None if e.kind == 'text' else e.value)
            for e in source.raw[max(first_event, event_stop - 128):event_stop]
        ]
        return dict(frame_times=[r['available_ns'] for r in selected],actions=actions,
                    action_events_total=event_count,actions_truncated=event_count>128,
                    image_sha256=hashlib.sha256(pixels).hexdigest(),
                    image_url='data:image/png;base64,'+base64.b64encode(pixels).decode('ascii'))
