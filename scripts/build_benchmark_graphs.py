"""Export graphs without presentation headers, footers or takeaway panels."""
import json
import zipfile
from scripts import build_benchmark_slides as source
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


def main():
    out=source.ROOT/'reports/graphs';out.mkdir(parents=True,exist_ok=True)
    plots=[('overall_accuracy',source.overall),('accuracy_by_task',source.task_results),
           ('accuracy_vs_cost',source.cost_accuracy),('model_choice_differences',source.model_choices),
           ('outcomes_when_models_differ',source.different_outcomes)]
    for name,build in plots:
        fig=build()
        for text in list(fig.texts):
            y=text.get_position()[1]
            if y>=.8 or y<.18:text.remove()
        for artist in list(fig.artists):
            if isinstance(artist,FancyBboxPatch) and artist.get_y()<.18:artist.remove()
        source.check_layout(fig)
        for ext in ['png','svg']:
            fig.savefig(out/f'{name}.{ext}',dpi=240,bbox_inches='tight',pad_inches=.14,facecolor='white')
        plt.close(fig)
    archive=out.parent/'mapevolve-graphs.zip'
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for name,_ in plots:
            for ext in ['png','svg']:z.write(out/f'{name}.{ext}',f'{name}.{ext}')
    with zipfile.ZipFile(archive) as z:assert z.testzip() is None
    print(json.dumps({'graphs':5,'formats':['PNG','SVG'],'directory':str(out),'archive':str(archive)},indent=2))


if __name__=='__main__':main()
