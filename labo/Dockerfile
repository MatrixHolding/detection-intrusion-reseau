FROM python:3.13-alpine
RUN apk add --no-cache nginx openssh openssh-server-pam tcpdump ethtool curl
RUN adduser -D -s /bin/sh etudiant \
 && echo "etudiant:$(head -c 24 /dev/urandom | base64)" | chpasswd \
 && ssh-keygen -A \
 && ssh-keygen -q -t ed25519 -N "" -f /etc/ssh/cle_labo \
 && install -d -o etudiant -m 700 /home/etudiant/.ssh \
 && install -o etudiant -m 600 /etc/ssh/cle_labo.pub /home/etudiant/.ssh/authorized_keys \
 && mkdir -p /etc/pam.d /srv/site \
 && printf 'auth required pam_unix.so\naccount required pam_unix.so\nsession required pam_permit.so\n' > /etc/pam.d/sshd \
 && for t in 1 4 20 90 400 1500; do head -c "${t}k" /dev/urandom > "/srv/site/$t.bin"; done \
 && printf 'server { listen 80; root /srv/site; client_header_timeout 300s; location = / { return 200 "labo\\n"; } }\n' > /etc/nginx/http.d/default.conf
COPY victime.sh client.py essais.py /labo/
CMD ["sleep", "infinity"]
