"""Le client normal : pages de tailles variées, commandes SSH par clé, une copie de fichier, avec des pauses."""

import random
import subprocess
import sys
import time

SSH = ["-i", "/etc/ssh/cle_labo", "-o", "StrictHostKeyChecking=no", "-o", "UserKnownHostsFile=/dev/null", "-o", "LogLevel=ERROR"]
alea = random.Random(8)


def page() -> None:
    fichiers = alea.choices(["", "1.bin", "4.bin", "20.bin", "90.bin", "400.bin", "1500.bin"], [5, 6, 6, 4, 3, 2, 1], k=alea.randint(1, 5))
    subprocess.run(["curl", "-s", "--limit-rate", f"{alea.choice([200, 800, 4000])}k", "-Z" if alea.random() < 0.3 else "-s",
                    *[a for f in fichiers for a in ("-o", "/dev/null", f"http://victime/{f}")]], check=True)


def commande() -> None:
    subprocess.run(["ssh", *SSH, "etudiant@victime", alea.choice(["uptime", "ls -la /srv/site", "ps", "df -h; sleep 2; date"])],
                   check=True, stdout=subprocess.DEVNULL)


def copie() -> None:
    subprocess.run(["scp", "-q", *SSH, f"etudiant@victime:/srv/site/{alea.choice(['90', '400', '1500'])}.bin", "/tmp/x"], check=True)


fin, n = time.time() + float(sys.argv[1]), 0
while time.time() < fin:
    alea.choices([page, commande, copie], [8, 2, 1])[0]()
    n += 1
    time.sleep(min(alea.expovariate(1 / 0.6), 4))
print(f"client : {n} échanges normaux")
