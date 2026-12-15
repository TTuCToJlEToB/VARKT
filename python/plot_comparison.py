"""Сопоставление телеметрии KSP и математической модели MR-3."""
import argparse
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--telemetry', default='mr3_telemetry.csv')
    p.add_argument('--model-dir', default='results')
    p.add_argument('--out', default='plots')
    args = p.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    d = pd.read_csv(args.telemetry, sep=';', decimal=',', encoding='utf-8-sig')
    if 'ut' not in d.columns:
        d = pd.read_csv(args.telemetry)
    d['t'] = d.ut - d.ut.iloc[0]
    models = [(pd.read_csv(Path(args.model_dir)/'model_A.csv'), 'Математическая модель', '--', '#20639b')]
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False,
                         'axes.grid':True,'grid.alpha':0.24,'axes.axisbelow':True,'legend.frameon':False,'figure.facecolor':'white'})
    def chart(name, xlabel, ylabel, col, modelcol, scale=1, xcol='t', modelx='t', xscale=1, xlim=None, ylim=None):
        fig, ax = plt.subplots(figsize=(8.5, 3.65))
        ax.plot(d[xcol]/xscale,d[col]/scale,label='KSP — телеметрия',color='#b53b38',lw=2.2)
        for m,label,ls,color in models:
            ax.plot(m[modelx]/xscale,m[modelcol]/scale,label=label,ls=ls,color=color,lw=1.8)
        ax.set(xlabel=xlabel,ylabel=ylabel)
        if xlim: ax.set_xlim(*xlim)
        if ylim: ax.set_ylim(*ylim)
        ax.legend(loc='best',fontsize=10)
        fig.tight_layout(pad=0.9)
        fig.savefig(out/(name+'.png'),dpi=220); plt.close(fig)
    tlim=(0,1220)
    chart('01_height','Время после старта, с','Высота, км','altitude_m','h',1000,xlim=tlim,ylim=(-5,210))
    chart('02_trajectory','Дальность по поверхности, км','Высота, км','altitude_m','h',1000,xcol='downrange_m',modelx='downrange',xscale=1000,xlim=(0,535),ylim=(-5,210))
    chart('03_inertial_speed','Время после старта, с','Инерциальная скорость, м/с','orbital_speed_ms','v_in',xlim=tlim,ylim=(0,2000))
    chart('04_surface_speed','Время после старта, с','Скорость относительно поверхности, м/с','speed_ms','v_surf',xlim=tlim,ylim=(0,1900))
    chart('05_g','Время после старта, с','Перегрузка, g','g_force','g_load',xlim=tlim,ylim=(-.25,10.3))
    chart('06_mass','Время после старта, с','Масса аппарата, т','mass_kg','m',1000,xlim=tlim,ylim=(0,15))
    chart('07_q','Время после старта, с','Скоростной напор, кПа','dynp_Pa','q',1000,xlim=(0,150))
    chart('08_descent','Время после старта, с','Высота, км','altitude_m','h',1000,xlim=(550,1220),ylim=(-.3,12))

if __name__ == '__main__': main()
