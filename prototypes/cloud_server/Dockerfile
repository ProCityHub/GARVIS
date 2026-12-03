FROM python:3.13-slim
WORKDIR /app
COPY . /app
RUN pip install --no-cache-dir . && useradd --create-home --uid 10001 garvis && mkdir /state && chown garvis:garvis /state
USER garvis
ENV GARVIS_HOME=/state
VOLUME ["/state"]
CMD ["garvis-heartbeat", "--root", "/state/heartbeat", "daemon"]
