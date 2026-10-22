"""Use installed Word conversion after documented LibreOffice absence.
The packaged render_docx rasterizer produces the page PNGs unchanged.
"""
import importlib.util, pathlib, os
R=pathlib.Path(__file__).resolve().parent
tool=pathlib.Path('C:/Users/xuan1/.codex/plugins/cache/openai-primary-runtime/documents/26.1011.11113/skills/documents/render_docx.py')
os.environ['PATH']='C:/Users/xuan1/.cache/codex-runtimes/codex-primary-runtime/dependencies/native/poppler/Library/bin'+os.pathsep+os.environ['PATH']
spec=importlib.util.spec_from_file_location('render_docx',tool);mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
mod.convert_to_pdf=lambda *args,**kwargs:(str(R/'word_render.pdf'),'Converted by installed Word 16 COM; LibreOffice unavailable')
pages=mod.rasterize(str(next(R.glob('*.docx'))),str(R/'render'),120,True,False)
print('Rendered',len(pages),'pages')
