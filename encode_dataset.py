import datasets

human = datasets.load_dataset('loader/basenji_tfrecord_loader.py', 'basenji_human', cache_dir='basenji/cached_dataset/')
mouse = datasets.load_dataset('loader/basenji_tfrecord_loader.py', 'basenji_mouse', cache_dir='basenji/cached_dataset/')
