import argparse
import csv
import numpy as np

p = argparse.ArgumentParser(description='Evaluasi stereo vision (cm)')
p.add_argument('--body', nargs='+', type=float, required=True)
p.add_argument('--length', nargs='+', type=float, required=True)
p.add_argument('--width', nargs='+', type=float, required=True)
p.add_argument('--output', default='evaluasi.csv')
a = p.parse_args()
rows = []
for name, values, gt in [('Tinggi orang', a.body, 174), ('Panjang buku', a.length, 30), ('Lebar buku', a.width, 21)]:
    v = np.array(values)
    if not np.all(np.isfinite(v) & (v > 0)):
        p.error('Pengukuran harus positif dan finite')
    mean = v.mean()
    rows.append((name, mean, gt, mean-gt, abs(mean-gt)/gt*100, f'{v.std(ddof=1):.2f}' if len(v)>1 else 'N/A'))
print(f'{"Besaran":<16}{"Program(cm)":>13}{"Asli(cm)":>11}{"Selisih":>10}{"Error %":>10}{"Std":>9}')
for name, mean, gt, diff, error, sd in rows:
    print(f'{name:<16}{mean:>13.2f}{gt:>11.2f}{diff:>10.2f}{error:>10.2f}{sd:>9}')
avg = np.mean([r[4] for r in rows])
print(f'\nRata-rata error relatif: {avg:.2f} %')
with open(a.output, 'w', newline='', encoding='utf-8-sig') as f:
    w = csv.writer(f)
    w.writerow(['Besaran','Program(cm)','Asli(cm)','Selisih(cm)','Error (%)','Std(cm)'])
    for name, mean, gt, diff, error, sd in rows:
        w.writerow([name, f'{mean:.2f}', f'{gt:.2f}', f'{diff:.2f}', f'{error:.2f}', sd])
    w.writerow(['Rata-rata error relatif','','','',f'{avg:.2f}',''])
print(f'Tabel evaluasi disimpan: {a.output}')